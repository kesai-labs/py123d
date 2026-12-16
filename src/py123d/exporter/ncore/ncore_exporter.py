"""Export a 123D log (or a time window of it) as an NCore V4 sequence, the input of NuRec and AlpaSim.

Written per sequence: the rig poses, the static sensor extrinsics, the camera intrinsics, the camera frames as JPEG,
the lidar sweeps as rays with per-point time stamps, and, if the log has ``box_detections_se3``, its boxes as cuboid
track observations. The 123D log is only read. Needs the ``ncore`` extra.

Conventions of the exported sequence:

- **World frame.** The NCore ``world`` is the rig pose of the first exported ego state with its yaw only, so z points
  up and the trajectory starts at the origin; ``world -> world_global`` stores that pose, the link back into the
  global frame of the log.
- **Cameras.** F-theta cameras only. Images are scaled by ``image_scale`` (area interpolation) and the intrinsics are
  scaled with them. A frame spans ``[time stamp, time stamp + rolling_shutter_us]``: 123D stamps the start of the
  top-to-bottom readout and has no field for its duration.
- **Lidars.** 123D stores lidar points in the rig frame, not motion compensated, with a time stamp per point. They are
  written as rays (direction and distance in the sensor frame) with those time stamps, so NCore compensates the motion
  itself. Returns inside the padded ego box and beyond ``max_range_m`` are dropped. A lidar whose boresight is not
  vertical (a solid-state unit) gets a sensor frame with x along its horizontal boresight and z up; a spinning lidar
  keeps its own frame. No lidar intrinsics are written (model-free lidar in NuRec).
- **Cuboids.** One observation per box and box frame, anchored in ``world`` at the time stamp of the frame, with
  ``LabelSource.AUTOLABEL``. Class names are the lower-case names of the log's box labels, renamed through
  ``cuboid_class_names``: NuRec assigns a track to a layer by an exact match of its class name against the layer's
  ``label_classes`` (``automobile``, ``heavy_truck``, ...), a name it does not know drops the track. Two-wheelers that
  never move more than ``parked_two_wheeler_m`` in the window are left out: NuRec treats every two-wheeler as moving,
  a parked one belongs to the background.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import numpy.typing as npt
from ncore.data import BBox3, CuboidTrackObservation, FThetaCameraModelParameters, LabelSource, ShutterType
from ncore.data.v4 import (
    CameraSensorComponent,
    CuboidsComponent,
    IntrinsicsComponent,
    LidarSensorComponent,
    MasksComponent,
    PosesComponent,
    SequenceComponentGroupsReader,
    SequenceComponentGroupsWriter,
)
from ncore.impl.common.transformations import HalfClosedInterval
from ncore.impl.data.v4.types import ComponentGroupAssignments
from scipy.spatial.transform import Rotation
from upath import UPath

from py123d.api.scene.arrow.arrow_scene_api import ArrowSceneAPI
from py123d.api.scene.arrow.modalities.sync_utils import get_modality_table
from py123d.datatypes.detections.box_detection_label import DefaultBoxDetectionLabel
from py123d.datatypes.sensors.ftheta_camera import FThetaCameraMetadata

logger = logging.getLogger(__name__)

#: Common box label names, in lower case -> class names of NuRec's dynamic layers (the PAI convention).
NUREC_CLASS_NAMES: Dict[str, str] = {
    "car": "automobile",
    "van": "automobile",
    "truck": "heavy_truck",
    "bus": "bus",
    "trailer": "trailer",
    "construction_vehicle": "Other Vehicle - Construction Vehicle",
    "emergency_vehicle": "Emergency Vehicle",
    "train": "train_or_tram_car",
    "motorcycle": "motorcycle",
    "bicycle": "bicycle",
    "scooter": "Personal mobility device",
    "pedestrian": "pedestrian",
    "traffic_officer": "pedestrian",
}

EGO_BOX_PADDING_M = np.array([0.3, 0.2, 0.6])  # half extents added to the ego box when dropping self returns
MIN_LIDAR_RANGE_M = 0.5
MIN_POINTS_PER_SWEEP = 100


@dataclass
class NCoreExportConfig:
    """What to export and how."""

    start_s: float = 0.0
    """Start of the exported window, in seconds after the first ego state of the log."""

    duration_s: Optional[float] = None
    """Length of the window in seconds; ``None`` exports to the end of the log."""

    cameras: Optional[List[str]] = None
    """Camera ids to export (``"ftcam_f0"``); ``None`` exports every camera of the log."""

    lidars: Optional[List[str]] = None
    """Lidar ids to export (``"lidar_top"``); ``None`` exports every lidar of the log."""

    image_scale: float = 0.5
    jpeg_quality: int = 93
    max_range_m: float = 250.0

    rolling_shutter_us: int = 0
    """Readout duration of the cameras in microseconds, which 123D does not store; 0 for a global shutter."""

    sequence_id: Optional[str] = None
    """Name of the sequence; default ``<dataset>_<log name>_s<start>_d<duration>``."""

    cuboid_instance: str = "autolabel"
    """Name of the cuboids component (NuRec's ``dataset.cuboids_component_group``)."""

    cuboid_source_version: str = "py123d"
    cuboid_class_names: Dict[str, str] = field(default_factory=lambda: dict(NUREC_CLASS_NAMES))

    parked_two_wheeler_m: Optional[float] = 1.0
    """Two-wheelers that stay within this distance (in metres) of their first box in the window are parked and left
    out; ``None`` exports them too."""


def level_world(first_rig_to_global: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """The world frame of the sequence in the global frame: the first rig pose with its yaw only (z up)."""
    world = first_rig_to_global.copy()
    yaw = Rotation.from_matrix(world[:3, :3]).as_euler("ZYX")[0]
    world[:3, :3] = Rotation.from_euler("Z", yaw).as_matrix()
    return world


def lidar_sensor_frame(lidar_to_rig: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Sensor frame of a lidar for NCore: its own frame if its z axis points up (a spinning lidar), otherwise the same
    origin with x along the horizontal boresight (the sensor's z axis) and z up."""
    rotation = lidar_to_rig[:3, :3]
    if abs(rotation[2, 2]) > 0.7:  # noqa: PLR2004
        return lidar_to_rig.copy()
    x_axis = rotation[:, 2].copy()
    x_axis[2] = 0.0
    x_axis /= np.linalg.norm(x_axis)
    z_axis = np.array([0.0, 0.0, 1.0])
    frame = np.eye(4)
    frame[:3, :3] = np.stack([x_axis, np.cross(z_axis, x_axis), z_axis], axis=1)
    frame[:3, 3] = lidar_to_rig[:3, 3]
    return frame


def scaled_ftheta_parameters(metadata: FThetaCameraMetadata, scale: float) -> FThetaCameraModelParameters:
    """NCore F-theta parameters of a 123D camera whose images are scaled by ``scale``.

    123D stores ``[cx, cy, forward polynomial (angle -> pixel radius), backward polynomial (radius -> angle)]`` in pixel
    index coordinates; NCore adds half a pixel itself, so the principal point moves as ``(c + 0.5) * scale - 0.5``.
    """
    intrinsics = np.asarray(metadata.intrinsics.array, dtype=np.float64)
    principal_point = (intrinsics[:2] + 0.5) * scale - 0.5
    angle_to_pixeldist = intrinsics[2:8] * scale
    pixeldist_to_angle = intrinsics[8:14] * (1.0 / scale) ** np.arange(6)
    width, height = int(round(metadata.width * scale)), int(round(metadata.height * scale))
    corners = np.array([[0, 0], [width, 0], [0, height], [width, height]], dtype=np.float64)
    max_radius = np.linalg.norm(corners - (principal_point + 0.5), axis=1).max()
    return FThetaCameraModelParameters(
        resolution=np.array([width, height], dtype=np.uint64),
        shutter_type=ShutterType.ROLLING_TOP_TO_BOTTOM,
        principal_point=principal_point.astype(np.float32),
        reference_poly=FThetaCameraModelParameters.PolynomialType.PIXELDIST_TO_ANGLE,
        pixeldist_to_angle_poly=pixeldist_to_angle.astype(np.float32),
        angle_to_pixeldist_poly=angle_to_pixeldist.astype(np.float32),
        max_angle=float(np.polyval(pixeldist_to_angle[::-1], max_radius)),
        linear_cde=np.array([1.0, 0.0, 0.0], dtype=np.float32),
    )


def cuboid_observation(
    track_token: str,
    label_name: str,
    box_global: npt.NDArray[np.float64],
    timestamp_us: int,
    global_to_world: npt.NDArray[np.float64],
    config: NCoreExportConfig,
) -> CuboidTrackObservation:
    """One box of the log (``[x, y, z, qw, qx, qy, qz, length, width, height]``, global frame) as an NCore observation."""
    centre = global_to_world[:3, :3] @ box_global[:3] + global_to_world[:3, 3]
    qw, qx, qy, qz = box_global[3:7]
    rotation = global_to_world[:3, :3] @ Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
    yaw = float(np.arctan2(rotation[1, 0], rotation[0, 0]))
    name = label_name.lower()
    return CuboidTrackObservation(
        track_id=track_token,
        class_id=config.cuboid_class_names.get(name, name),
        timestamp_us=timestamp_us,
        reference_frame_id="world",
        reference_frame_timestamp_us=timestamp_us,
        bbox3=BBox3(
            centroid=tuple(float(v) for v in centre), dim=tuple(float(v) for v in box_global[7:10]), rot=(0.0, 0.0, yaw)
        ),
        source=LabelSource.AUTOLABEL,
        source_version=config.cuboid_source_version,
    )


def _stems(log_dir: Path, prefix: str) -> List[str]:
    return sorted(path.name[len(prefix) : -len(".arrow")] for path in log_dir.glob(f"{prefix}*.arrow"))


def _matrices(poses: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """``[n, 7]`` poses (x, y, z, qw, qx, qy, qz) as ``[n, 4, 4]`` matrices."""
    matrices = np.tile(np.eye(4), (len(poses), 1, 1))
    matrices[:, :3, :3] = Rotation.from_quat(poses[:, [4, 5, 6, 3]]).as_matrix()
    matrices[:, :3, 3] = poses[:, :3]
    return matrices


def export_log_to_ncore(log_dir: Path, output_dir: Path, config: NCoreExportConfig) -> Path:
    """Export ``log_dir`` into ``<output_dir>/<sequence id>/``; returns the sequence JSON to hand to NuRec."""
    log_dir = Path(log_dir)
    scene = ArrowSceneAPI(log_dir)
    cameras = config.cameras or _stems(log_dir, "camera.")
    lidars = config.lidars or _stems(log_dir, "lidar.")
    camera_metadata = {metadata.camera_id.name.lower(): metadata for metadata in scene.get_camera_metadatas().values()}
    lidar_metadata = {metadata.lidar_id.name.lower(): metadata for metadata in scene.get_lidar_metadatas().values()}
    for camera in cameras:
        if not isinstance(camera_metadata[camera], FThetaCameraMetadata):
            raise NotImplementedError(f"camera {camera}: only F-theta cameras are exported")

    # Poses: the ego states of the window, re-referenced to the levelled first pose.
    ego = get_modality_table(log_dir, "ego_state_se3")
    ego_ts = ego["ego_state_se3.timestamp_us"].to_numpy().astype(np.int64)
    window_start = int(ego_ts[0] + config.start_s * 1e6)
    window_end = int(ego_ts[-1]) if config.duration_s is None else int(window_start + config.duration_s * 1e6)
    in_window = (ego_ts >= window_start) & (ego_ts <= window_end)
    pose_ts = ego_ts[in_window]
    rig_to_global = _matrices(ego["ego_state_se3.imu_se3"].combine_chunks().values.to_numpy().reshape(-1, 7)[in_window])
    t_start, t_end = int(pose_ts[0]), int(pose_ts[-1])  # the sequence spans the poses, both ends included
    world_to_global = level_world(rig_to_global[0])
    global_to_world = np.linalg.inv(world_to_global)

    duration = (t_end - t_start) / 1e6 if config.duration_s is None else config.duration_s
    sequence_id = config.sequence_id or f"{scene.dataset}_{log_dir.name}_s{config.start_s:g}_d{duration:g}"
    ego_metadata = scene.get_ego_state_se3_metadata()
    centre_in_rig = np.asarray(ego_metadata.center_to_imu_se3.array, dtype=np.float64)[:3]
    ego_size = np.array([ego_metadata.length, ego_metadata.width, ego_metadata.height])
    groups = ComponentGroupAssignments.create(
        camera_ids=cameras,
        lidar_ids=lidars,
        radar_ids=[],
        point_clouds_ids=[],
        camera_labels_ids=[],
        profile="separate-sensors",
    )
    writer = SequenceComponentGroupsWriter(
        output_dir_path=UPath(output_dir) / sequence_id,
        store_base_name=sequence_id,
        sequence_id=sequence_id,
        sequence_timestamp_interval_us=HalfClosedInterval.from_start_end(t_start, t_end),
        store_type="itar",
        generic_meta_data={
            "source": "py123d",
            "source_dataset": str(scene.dataset),
            "source_log": log_dir.name,
            "start_s": config.start_s,
            "duration_s": duration,
            "calibration_type": "py123d",
            "egomotion_type": "py123d:ego_state_se3",
            "vehicle-bbox": {"centroid": centre_in_rig.tolist(), "dim": ego_size.tolist(), "rot": [0.0, 0.0, 0.0]},
        },
    )

    poses = writer.register_component_writer(
        PosesComponent.Writer,
        component_instance_name="default",
        group_name=groups.poses_component_group,
        generic_meta_data={"calibration_type": "py123d", "egomotion_type": "py123d:ego_state_se3"},
    )
    poses.store_dynamic_pose(
        source_frame_id="rig",
        target_frame_id="world",
        poses=(global_to_world[None] @ rig_to_global).astype(np.float32),
        timestamps_us=pose_ts.astype(np.uint64),
    )
    poses.store_static_pose(source_frame_id="world", target_frame_id="world_global", pose=world_to_global)
    lidar_frames = {}
    for camera in cameras:
        camera_to_rig = _matrices(np.asarray(camera_metadata[camera].camera_to_imu_se3.array, dtype=np.float64)[None])[
            0
        ]
        poses.store_static_pose(source_frame_id=camera, target_frame_id="rig", pose=camera_to_rig.astype(np.float32))
    for lidar in lidars:
        lidar_to_rig = _matrices(np.asarray(lidar_metadata[lidar].lidar_to_imu_se3.array, dtype=np.float64)[None])[0]
        lidar_frames[lidar] = lidar_sensor_frame(lidar_to_rig)
        poses.store_static_pose(
            source_frame_id=lidar, target_frame_id="rig", pose=lidar_frames[lidar].astype(np.float32)
        )

    intrinsics = writer.register_component_writer(
        IntrinsicsComponent.Writer, component_instance_name="default", group_name=groups.intrinsics_component_group
    )
    masks = writer.register_component_writer(
        MasksComponent.Writer, component_instance_name="default", group_name=groups.masks_component_group
    )
    for camera in cameras:
        intrinsics.store_camera_intrinsics(
            camera_id=camera,
            camera_model_parameters=scaled_ftheta_parameters(camera_metadata[camera], config.image_scale),
        )
        masks.store_camera_masks(camera_id=camera, mask_images={})  # ego masks come from NuRec's aux data

    for camera in cameras:
        _write_camera(writer, groups, scene, log_dir, camera, (t_start, t_end), config)
    ego_box = (centre_in_rig, ego_size / 2 + EGO_BOX_PADDING_M)
    for lidar in lidars:
        _write_lidar(writer, groups, scene, log_dir, lidar, lidar_frames[lidar], (t_start, t_end), ego_box, config)

    # NCore expects a (possibly empty) default cuboids component; the labels of the log go into their own component.
    default_cuboids = writer.register_component_writer(
        CuboidsComponent.Writer,
        component_instance_name="default",
        group_name=groups.cuboid_track_observations_component_group,
    )
    default_cuboids.store_observations([])
    if (log_dir / "box_detections_se3.arrow").is_file():
        observations = _cuboid_observations(scene, log_dir, (t_start, t_end), global_to_world, config)
        cuboids = writer.register_component_writer(
            CuboidsComponent.Writer, component_instance_name=config.cuboid_instance, group_name=config.cuboid_instance
        )
        cuboids.store_observations(observations)
        logger.info(f"cuboids: {len(observations)} observations of {len({o.track_id for o in observations})} tracks")

    sequence_json = Path(output_dir) / sequence_id / f"{sequence_id}.json"
    with sequence_json.open("w") as file:
        json.dump(SequenceComponentGroupsReader(writer.finalize()).get_sequence_meta().to_dict(), file, indent=2)
    logger.info(f"wrote {sequence_json}")
    return sequence_json


def _write_camera(
    writer: SequenceComponentGroupsWriter,
    groups: ComponentGroupAssignments,
    scene: ArrowSceneAPI,
    log_dir: Path,
    camera: str,
    interval: Tuple[int, int],
    config: NCoreExportConfig,
) -> None:
    key = f"camera.{camera}"
    table = get_modality_table(log_dir, key)
    starts = np.sort(table[f"{key}.timestamp_us"].to_numpy().astype(np.int64))
    component = writer.register_component_writer(
        CameraSensorComponent.Writer, component_instance_name=camera, group_name=groups.camera_component_groups[camera]
    )
    count = 0
    for start in starts:
        end = int(start) + config.rolling_shutter_us
        if start < interval[0] or end > interval[1]:
            continue
        frame = scene.get_camera_at_timestamp(int(start), camera, criteria="exact")
        image = np.asarray(frame.image)
        if config.image_scale != 1.0:
            size = (int(round(image.shape[1] * config.image_scale)), int(round(image.shape[0] * config.image_scale)))
            image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        _, jpeg = cv2.imencode(
            ".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, config.jpeg_quality]
        )
        exposure = float(frame.exposure_factor) if frame.exposure_factor is not None else 1.0
        component.store_frame(
            image_binary_data=jpeg.tobytes(),
            image_format="jpeg",
            frame_timestamps_us=np.array([start, end], dtype=np.uint64),
            generic_data={},
            generic_meta_data={"exposure_factor": exposure},
        )
        count += 1
    logger.info(f"camera {camera}: {count} frames")


def _write_lidar(
    writer: SequenceComponentGroupsWriter,
    groups: ComponentGroupAssignments,
    scene: ArrowSceneAPI,
    log_dir: Path,
    lidar: str,
    sensor_to_rig: npt.NDArray[np.float64],
    interval: Tuple[int, int],
    ego_box: Tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]],
    config: NCoreExportConfig,
) -> None:
    key = f"lidar.{lidar}"
    table = get_modality_table(log_dir, key)
    starts = table[f"{key}.timestamp_us"].to_numpy().astype(np.int64)
    ends = table[f"{key}.end_timestamp_us"].to_numpy().astype(np.int64)
    component = writer.register_component_writer(
        LidarSensorComponent.Writer, component_instance_name=lidar, group_name=groups.lidar_component_groups[lidar]
    )
    count = 0
    for index in np.argsort(starts):
        if starts[index] < interval[0] or ends[index] > interval[1]:
            continue
        sweep = scene.get_lidar_at_timestamp(int(starts[index]), lidar, criteria="exact")
        xyz_rig = np.asarray(sweep.xyz, dtype=np.float64)
        point_ts = np.asarray(sweep.timestamps, dtype=np.int64)
        intensity = np.asarray(sweep.intensity, dtype=np.float32) / 255.0
        points = (xyz_rig - sensor_to_rig[:3, 3]) @ sensor_to_rig[:3, :3]  # rig -> sensor
        distance = np.linalg.norm(points, axis=1)
        keep = ~np.all(np.abs(xyz_rig - ego_box[0]) < ego_box[1], axis=1)
        keep &= (distance > MIN_LIDAR_RANGE_M) & (distance < config.max_range_m)
        keep &= (point_ts >= interval[0]) & (point_ts <= interval[1])
        if keep.sum() < MIN_POINTS_PER_SWEEP:
            continue
        order = np.flatnonzero(keep)[np.argsort(point_ts[keep], kind="stable")]
        points, distance, point_ts, intensity = points[order], distance[order], point_ts[order], intensity[order]
        direction = (points / distance[:, None]).astype(np.float32)
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        frame_start = max(min(int(starts[index]), int(point_ts[0])), interval[0])
        frame_end = min(max(int(ends[index]), int(point_ts[-1])), interval[1])
        component.store_frame(
            direction=direction,
            timestamp_us=point_ts.astype(np.uint64),
            model_element=None,
            distance_m=distance.astype(np.float32)[None],
            intensity=intensity[None],
            frame_timestamps_us=np.array([frame_start, frame_end], dtype=np.uint64),
            generic_data={},
            generic_meta_data={},
        )
        count += 1
    logger.info(f"lidar {lidar}: {count} sweeps")


def _cuboid_observations(
    scene: ArrowSceneAPI,
    log_dir: Path,
    interval: Tuple[int, int],
    global_to_world: npt.NDArray[np.float64],
    config: NCoreExportConfig,
) -> List[CuboidTrackObservation]:
    timestamps = get_modality_table(log_dir, "box_detections_se3")["box_detections_se3.timestamp_us"].to_numpy()
    observations = []
    first_centres: Dict[str, npt.NDArray[np.float64]] = {}
    parked: Dict[str, bool] = {}  # per two-wheeler
    for timestamp in timestamps.astype(np.int64):
        if not interval[0] <= timestamp < interval[1]:
            continue
        frame = scene.get_box_detections_se3_at_timestamp(int(timestamp), criteria="exact")
        for detection in frame.box_detections:
            box = np.asarray(detection.bounding_box_se3.array, dtype=np.float64)
            attributes = detection.attributes
            token = str(attributes.track_token)
            observations.append(
                cuboid_observation(token, attributes.label.name, box, int(timestamp), global_to_world, config)
            )
            limit = config.parked_two_wheeler_m
            if limit is not None and attributes.label.to_default() == DefaultBoxDetectionLabel.TWO_WHEELER:
                first = first_centres.setdefault(token, box[:3])
                parked[token] = parked.get(token, True) and bool(np.linalg.norm(box[:3] - first) <= limit)
    if any(parked.values()):
        logger.info(f"cuboids: {sum(parked.values())} parked two-wheelers left out")
    return [observation for observation in observations if not parked.get(observation.track_id, False)]
