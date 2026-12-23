"""Export a 123D log (or a time window of it) as an NCore V4 sequence, the input of NuRec and AlpaSim.

Written per sequence: the rig poses, the static sensor extrinsics, the camera intrinsics, the camera frames as JPEG,
the lidar sweeps as rays with per-point time stamps, and, if the log has ``box_detections_se3``, its boxes as cuboid
track observations. The 123D log is only read. Needs the ``ncore`` extra.

Conventions of the exported sequence:

- **Rig frame.** NCore's ``rig`` (AlpaSim: "the center of the rear axle, projected onto the ground plane") is the 123D
  rear axle frame (``rear_axle_to_imu_se3``) moved down to the bottom of the ego box. Poses, sensor extrinsics, lidar
  points and the ``vehicle-bbox`` are written relative to it. For a log whose IMU frame is already there (rear axle
  at the IMU, box centre half the box height above it) the rig is the IMU frame.
- **World frame.** The NCore ``world`` is the rig pose of the first exported ego state with its yaw only, so z points
  up and the trajectory starts at the origin; ``world -> world_global`` stores that pose, the link back into the
  global frame of the log.
- **Cameras.** F-theta cameras only. Images are scaled by ``image_scale`` (area interpolation) and the intrinsics are
  scaled with them. 123D holds one time stamp per frame and no field for the duration of its top-to-bottom readout, nor
  for the instant of the readout that the stamp marks; that differs by parser (the NCore parser stamps a frame with
  NCore's end-of-frame time). A frame spans ``[time stamp, time stamp + rolling_shutter_us]`` if
  ``camera_timestamp_at`` is ``"start"`` and ``[time stamp - rolling_shutter_us, time stamp]`` if it is ``"end"``.
- **Lidars.** NCore takes rays as the sensor measured them, each with its time stamp, and compensates the motion
  itself. 123D stores lidar points in the IMU frame, either as measured (each point in the frame at its own time
  stamp) or motion compensated into the frame at one time. The points of a compensated sweep are moved back to where
  the sensor measured them, with the ego poses of the log; a sweep without per-point time stamps is written with every
  point at its compensation time. The compensation time comes from ``lidar_compensated_to`` (the start or the end of
  the sweep, or the time stamp of the ego state on its sync row), or else from the sweep's load kwargs
  (``target_timestamp_us``, written by parsers that compensate on load, as ZOD's). Only a lidar table that links to the
  source files has load kwargs: one that stores the points themselves (a binary codec, ``py123d-transcode``) has lost
  that time and needs the option. Without either, the points are taken as measured, with a warning, as the log does
  not say which it is. The points of a merged lidar table are split per sensor by their lidar ids. Returns inside the
  padded ego box and beyond ``max_range_m`` are dropped. A lidar whose boresight is not vertical (a solid-state unit)
  gets a sensor frame with x along its horizontal boresight and z up; a spinning lidar keeps its own frame. No lidar
  intrinsics are written (model-free lidar in NuRec).
- **Cuboids.** One observation per box and box frame, anchored in ``world`` at the time stamp of the frame, with
  ``LabelSource.AUTOLABEL``. NuRec assigns a track to a layer by an exact match of its class name against the layer's
  ``label_classes`` (``automobile``, ``heavy_truck``, ...); a name it does not know drops the track. The class name is
  the lower-case name of the box label renamed through ``cuboid_class_names``, kept if it already is a NuRec name
  there, or else the NuRec name of the label's default class (vehicle, train, two-wheeler, person); other labels keep
  their lower-case name.
  Two-wheelers seen for at least ``parked_two_wheeler_min_s`` that never move more than ``parked_two_wheeler_m`` in
  the window are left out: NuRec treats every two-wheeler as moving, a parked one belongs to the background.
  The traffic lights of the log's map are boxes too, whether the log has boxes or not: the housing of each light
  within ``max_range_m`` of the drive, of class ``traffic_light_class``, at the first and the last time stamp of the
  sequence. A map without elevation has no height for its lights, so they are left out with a warning.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np
import numpy.typing as npt
import pyarrow as pa
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp

from py123d.api.scene.arrow.arrow_scene_api import ArrowSceneAPI
from py123d.api.scene.arrow.modalities.arrow_lidar import ArrowLidarReader
from py123d.api.scene.arrow.modalities.sync_utils import get_modality_table, get_sync_table
from py123d.api.scene.arrow.modalities.utils import all_columns_in_schema
from py123d.common.io.camera.color_correction import ColorCorrection, load_color_corrections
from py123d.common.utils.dependencies import check_dependencies
from py123d.datatypes.detections.box_detection_label import BoxDetectionLabel, DefaultBoxDetectionLabel
from py123d.datatypes.map_objects.map_layer_types import MapLayer
from py123d.datatypes.map_objects.map_objects import TrafficLight
from py123d.datatypes.modalities.base_modality import ModalityType
from py123d.datatypes.sensors.base_camera import CameraID
from py123d.datatypes.sensors.ftheta_camera import FThetaCameraMetadata
from py123d.datatypes.sensors.lidar import Lidar, LidarID, get_individual_lidar
from py123d.geometry import BoundingBoxSE3Index, PoseSE3Index
from py123d.geometry.utils.rotation_utils import (
    get_rotation_matrices_from_quaternion_array,
    get_rotation_matrix_from_quaternion_array,
)

check_dependencies(["ncore"], "ncore")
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
from upath import UPath  # comes with nvidia-ncore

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

#: NuRec class names of the default classes, for box labels whose name is not in ``cuboid_class_names``
#: (``VEHICLE_CAR``, ``TYPE_VEHICLE``, ``HUMAN_PEDESTRIAN_ADULT``, ...).
NUREC_DEFAULT_CLASS_NAMES: Dict[DefaultBoxDetectionLabel, str] = {
    DefaultBoxDetectionLabel.VEHICLE: "automobile",
    DefaultBoxDetectionLabel.TRAIN: "train_or_tram_car",
    DefaultBoxDetectionLabel.TWO_WHEELER: "bicycle",
    DefaultBoxDetectionLabel.PERSON: "pedestrian",
}

EGO_BOX_PADDING_M = np.array([0.3, 0.2, 0.6])  # half extents added to the ego box when dropping self returns
MIN_LIDAR_RANGE_M = 0.5
MIN_POINTS_PER_SWEEP = 100
MERGED_LIDAR = LidarID.LIDAR_MERGED.serialize()  # "lidar_merged"
#: values of ``NCoreExportConfig.camera_timestamp_at`` and ``NCoreExportConfig.lidar_compensated_to``
CAMERA_TIMESTAMP_AT = ("start", "end")
LIDAR_COMPENSATED_TO = ("start", "end", "ego_state", "point_time")
EGO_STATE_KEY = "ego_state_se3"
#: columns the box reader needs; a table without one of them reads as no boxes at all
BOX_COLUMNS = ["timestamp_us", "bounding_box_se3", "track_token", "label", "velocity_3d", "num_lidar_points"]


@dataclass
class NCoreExportConfig:
    """What to export and how."""

    start_s: float = 0.0
    """Start of the exported window, in seconds after the first ego state of the log."""

    duration_s: Optional[float] = None
    """Length of the window in seconds; ``None`` exports to the end of the log."""

    cameras: Optional[List[str]] = None
    """Camera ids to export (``"ftcam_f0"``); ``None`` exports every camera of the log, ``[]`` none."""

    lidars: Optional[List[str]] = None
    """Lidar ids to export (``"lidar_top"``); ``None`` exports every lidar of the log, ``[]`` none."""

    image_scale: float = 0.5
    jpeg_quality: int = 93
    max_range_m: float = 250.0
    """Lidar returns beyond this range are dropped, and so are the traffic lights of the map that are farther than
    this from every rig position of the sequence."""

    rolling_shutter_us: int = 0
    """Readout duration of the cameras in microseconds, which 123D does not store; 0 for a global shutter."""

    camera_timestamp_at: str = "start"
    """Instant of the readout that the camera time stamps of the log mark, which 123D does not store: ``"start"`` or
    ``"end"`` (logs of the NCore parser, which stamps a frame with NCore's end-of-frame time). It places the readout
    of ``rolling_shutter_us`` after or before the time stamp; without a rolling shutter both are the same."""

    lidar_compensated_to: Optional[str] = None
    """Time the log's lidar points are motion compensated to: ``"start"`` or ``"end"`` of the sweep, ``"ego_state"``
    (the time stamp of the ego state on the sweep's sync row, for parsers that compensate into that pose, as ZOD's),
    or ``"point_time"`` (not compensated: each point as measured at its own time stamp). ``None`` takes the time from
    the sweep's load kwargs (``target_timestamp_us``) if the lidar table has them, which one that stores the points
    themselves (a binary codec, ``py123d-transcode``) does not. Otherwise it takes every point as measured and warns,
    as the log does not say whether its points are compensated; a log without per-point time stamps then needs this
    option."""

    sequence_id: Optional[str] = None
    """Name of the sequence; default ``<dataset>_<log name>_s<start>_d<duration>``."""

    cuboid_instance: str = "autolabel"
    """Name of the cuboids component (NuRec's ``dataset.cuboids_component_group``)."""

    cuboid_source_version: str = "py123d"
    cuboid_class_names: Dict[str, str] = field(default_factory=lambda: dict(NUREC_CLASS_NAMES))
    """Box label names (lower case) -> NuRec class names. A label mapped to itself keeps its name, which NuRec does not
    move (a label for parked two-wheelers); a label not in here gets the NuRec name of its default class. The
    command's config lists this map, so ``+config.cuboid_class_names.<label>=<class>`` adds one entry to it."""

    parked_two_wheeler_m: Optional[float] = 1.0
    """Two-wheelers that stay within this distance (in metres) of their first box in the window are parked and left
    out; ``None`` exports them too."""

    parked_two_wheeler_min_s: float = 1.0
    """A two-wheeler is only taken for parked if its boxes in the window span at least this many seconds; one seen
    for less is exported, as it may be moving slowly."""

    traffic_light_class: Optional[str] = "traffic_light"
    """Class name of the boxes the traffic lights of the log's map are exported as, one track per light that stays in
    place over the window; ``None`` exports no light. Only the lights within ``max_range_m`` of the drive are
    exported, and none of a map without elevation."""

    color_correction: Optional[Path] = None
    """Optional JSON of color corrections per camera (see ``load_color_corrections``), applied when the images are
    loaded; ``None`` exports them as stored."""


def level_world(first_rig_to_global: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """The world frame of the sequence in the global frame: the first rig pose with its yaw only (z up).

    :param first_rig_to_global: The first exported rig pose in the global frame, a 4x4 matrix.
    :return: ``world -> global`` as a 4x4 matrix.
    """
    world = first_rig_to_global.copy()
    yaw = Rotation.from_matrix(world[:3, :3]).as_euler("ZYX")[0]
    world[:3, :3] = Rotation.from_euler("Z", yaw).as_matrix()
    return world


def rig_to_imu(
    rear_axle_to_imu: npt.NDArray[np.float64], center_to_imu: npt.NDArray[np.float64], height: float
) -> npt.NDArray[np.float64]:
    """The NCore rig in the 123D IMU frame: the rear axle frame moved along its z axis to the bottom of the ego box.

    :param rear_axle_to_imu: The rear axle frame in the IMU frame (``rear_axle_to_imu_se3``), a 4x4 matrix.
    :param center_to_imu: The centre of the ego box in the IMU frame (``center_to_imu_se3``), a 4x4 matrix.
    :param height: Height of the ego box in metres; its centre lies ``height / 2`` above the ground.
    :return: ``rig -> imu`` as a 4x4 matrix.
    """
    centre_in_rear_axle = np.linalg.inv(rear_axle_to_imu) @ center_to_imu
    to_ground = np.eye(4)
    to_ground[2, 3] = centre_in_rear_axle[2, 3] - height / 2
    return rear_axle_to_imu @ to_ground


def lidar_sensor_frame(lidar_to_rig: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Sensor frame of a lidar for NCore: its own frame if its z axis points up (a spinning lidar), otherwise the same
    origin with x along the horizontal boresight (the sensor's z axis) and z up.

    :param lidar_to_rig: The lidar frame of the log in the rig frame, a 4x4 matrix.
    :return: ``sensor -> rig`` of the exported lidar as a 4x4 matrix.
    """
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

    :param metadata: The F-theta camera of the log.
    :param scale: Factor the images are scaled by.
    :return: The intrinsics of the scaled images.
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


def camera_frame_interval(timestamp_us: int, rolling_shutter_us: int, timestamp_at: str) -> Tuple[int, int]:
    """The readout interval of a camera frame, of which the log holds one time stamp.

    :param timestamp_us: The time stamp of the frame in the log.
    :param rolling_shutter_us: Duration of the readout in microseconds; 0 for a global shutter.
    :param timestamp_at: The instant of the readout that the time stamp marks: ``"start"`` or ``"end"``.
    :return: Start and end of the readout in microseconds.
    """
    if timestamp_at == "end":
        return timestamp_us - rolling_shutter_us, timestamp_us
    return timestamp_us, timestamp_us + rolling_shutter_us


def nurec_class_name(label: BoxDetectionLabel, class_names: Dict[str, str]) -> str:
    """The NuRec class name of a box label: its lower-case name renamed through ``class_names``, kept if it is one of
    the NuRec names there (PAI's ``heavy_truck``), else the NuRec name of its default class, else its lower-case name
    (a class NuRec does not move).

    :param label: The label of a box.
    :param class_names: Box label names (lower case) -> NuRec class names (``cuboid_class_names``).
    :return: The class name of the cuboid track.
    """
    name = label.name.lower()
    if name in class_names:
        return class_names[name]
    if name in class_names.values():
        return name
    return NUREC_DEFAULT_CLASS_NAMES.get(label.to_default(), name)


def cuboid_observation(
    track_token: str,
    label: BoxDetectionLabel,
    box_global: npt.NDArray[np.float64],
    timestamp_us: int,
    global_to_world: npt.NDArray[np.float64],
    config: NCoreExportConfig,
) -> CuboidTrackObservation:
    """One box of the log as an NCore cuboid observation, anchored in ``world`` at its time stamp.

    :param track_token: Track of the box.
    :param label: Label of the box.
    :param box_global: The box in the global frame, indexed by :class:`~py123d.geometry.BoundingBoxSE3Index`.
    :param timestamp_us: Time stamp of the box frame.
    :param global_to_world: ``global -> world`` as a 4x4 matrix.
    :param config: The export configuration (class names and source version).
    :return: The observation, with the yaw of the box in ``world``.
    """
    class_id = nurec_class_name(label, config.cuboid_class_names)
    return _observation(track_token, class_id, box_global, timestamp_us, global_to_world, config)


def lights_near_drive(
    traffic_lights: Iterable[TrafficLight], rig_xy: npt.NDArray[np.float64], max_distance_m: float
) -> List[TrafficLight]:
    """The traffic lights near a drive: a map may cover a whole city, a sequence needs the lights along its drive.

    :param traffic_lights: The traffic lights, with their housing boxes in the global frame.
    :param rig_xy: The rig positions of the sequence in the global frame, shape (N, 2).
    :param max_distance_m: A light farther than this from every rig position is left out (in the ground plane).
    :return: The lights near the drive, in their order.
    """
    lights = list(traffic_lights)
    if not lights:
        return []
    centres_xy = np.array([np.asarray(light.bounding_box_se3.array, dtype=np.float64)[:2] for light in lights])
    distance_m, _ = cKDTree(rig_xy).query(centres_xy)
    return [light for light, distance in zip(lights, distance_m) if distance <= max_distance_m]


def _traffic_lights(
    scene: ArrowSceneAPI, rig_xy: npt.NDArray[np.float64], config: NCoreExportConfig
) -> List[TrafficLight]:
    """The traffic lights of the scene's map that are exported as boxes: those within ``max_range_m`` of the drive.
    None if ``traffic_light_class`` is ``None`` or the scene has no map, and none of a map without elevation: the
    height of its lights is not a height in the global frame."""
    map_api = scene.get_map_api() if config.traffic_light_class is not None else None
    if map_api is None or MapLayer.TRAFFIC_LIGHT not in map_api.get_available_map_layers():
        return []
    lights = lights_near_drive(map_api.get_all_map_objects_in_layer(MapLayer.TRAFFIC_LIGHT), rig_xy, config.max_range_m)
    if lights and not map_api.map_metadata.map_has_z:
        logger.warning(
            f"cuboids: the map has no elevation, so the {len(lights)} traffic lights near the drive have no height "
            f"in the world and are not exported"
        )
        return []
    return lights


def traffic_light_observations(
    traffic_lights: Iterable[TrafficLight],
    window_us: Tuple[int, int],
    global_to_world: npt.NDArray[np.float64],
    config: NCoreExportConfig,
) -> List[CuboidTrackObservation]:
    """The traffic lights of a map as NCore cuboid observations: the housing of each light as a box at both ends of
    the window, so that its track ``traffic_light_<object id>`` spans the sequence without moving.

    :param traffic_lights: The traffic lights, with their housing boxes in the global frame.
    :param window_us: First and last time stamp of the sequence.
    :param global_to_world: ``global -> world`` as a 4x4 matrix.
    :param config: The export configuration (``traffic_light_class`` and source version).
    :return: Two observations per light, none if ``traffic_light_class`` is ``None``.
    """
    if config.traffic_light_class is None:
        return []
    return [
        _observation(
            f"traffic_light_{light.object_id}",
            config.traffic_light_class,
            np.asarray(light.bounding_box_se3.array, dtype=np.float64),
            int(timestamp_us),
            global_to_world,
            config,
        )
        for light in traffic_lights
        for timestamp_us in window_us
    ]


def _observation(
    track_token: str,
    class_id: str,
    box_global: npt.NDArray[np.float64],
    timestamp_us: int,
    global_to_world: npt.NDArray[np.float64],
    config: NCoreExportConfig,
) -> CuboidTrackObservation:
    """A box in the global frame as an NCore cuboid observation, anchored in ``world`` at its time stamp.

    :param track_token: Track of the box.
    :param class_id: Class name of the box.
    :param box_global: The box in the global frame, indexed by :class:`~py123d.geometry.BoundingBoxSE3Index`.
    :param timestamp_us: Time stamp of the box.
    :param global_to_world: ``global -> world`` as a 4x4 matrix.
    :param config: The export configuration (source version).
    :return: The observation, with the yaw of the box in ``world``.
    """
    centre = global_to_world[:3, :3] @ box_global[BoundingBoxSE3Index.XYZ] + global_to_world[:3, 3]
    box_rotation = get_rotation_matrix_from_quaternion_array(box_global[BoundingBoxSE3Index.QUATERNION])
    rotation = global_to_world[:3, :3] @ box_rotation
    yaw = float(np.arctan2(rotation[1, 0], rotation[0, 0]))
    return CuboidTrackObservation(
        track_id=track_token,
        class_id=class_id,
        timestamp_us=timestamp_us,
        reference_frame_id="world",
        reference_frame_timestamp_us=timestamp_us,
        bbox3=BBox3(
            centroid=tuple(float(v) for v in centre),
            dim=tuple(float(v) for v in box_global[BoundingBoxSE3Index.EXTENT]),
            rot=(0.0, 0.0, yaw),
        ),
        source=LabelSource.AUTOLABEL,
        source_version=config.cuboid_source_version,
    )


class PoseInterpolator:
    """Poses of a trajectory at any time: translation linear, rotation slerp, clamped to the first and last pose."""

    def __init__(self, timestamps_us: npt.NDArray[np.int64], poses: npt.NDArray[np.float64]) -> None:
        """
        :param timestamps_us: ``[n]`` time stamps; of repeated ones, the first pose is kept.
        :param poses: ``[n, 4, 4]`` poses at these time stamps.
        """
        timestamps_us, first = np.unique(np.asarray(timestamps_us, dtype=np.int64), return_index=True)
        self._times = timestamps_us.astype(np.float64)
        self._poses = poses[first]
        self._slerp = Slerp(self._times, Rotation.from_matrix(self._poses[:, :3, :3])) if len(self._times) > 1 else None

    def __call__(self, timestamps_us: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """The poses at some time stamps.

        :param timestamps_us: ``[n]`` time stamps.
        :return: ``[n, 4, 4]`` poses.
        """
        times = np.clip(np.asarray(timestamps_us, dtype=np.float64).reshape(-1), self._times[0], self._times[-1])
        if self._slerp is None:
            return np.repeat(self._poses[:1], len(times), axis=0)
        poses = np.tile(np.eye(4), (len(times), 1, 1))
        poses[:, :3, :3] = self._slerp(times).as_matrix()
        for axis in range(3):
            poses[:, axis, 3] = np.interp(times, self._times, self._poses[:, axis, 3])
        return poses


def uncompensate(
    xyz: npt.NDArray[np.float64],
    point_ts: npt.NDArray[np.int64],
    reference_us: int,
    body_to_global: PoseInterpolator,
) -> npt.NDArray[np.float64]:
    """Points compensated into the body frame at ``reference_us`` -> each point in the body frame at its own time
    stamp, where the sensor measured it: ``p_i = T(t_i)^-1 T(t_ref) p``.

    :param xyz: ``[n, 3]`` points in the body frame at ``reference_us``.
    :param point_ts: ``[n]`` time stamps of the points.
    :param reference_us: Time the points are compensated to.
    :param body_to_global: Poses of the body frame in the global frame.
    :return: ``[n, 3]`` points, each in the body frame at its own time stamp.
    """
    reference = body_to_global([reference_us])[0]
    in_global = xyz @ reference[:3, :3].T + reference[:3, 3]
    times, inverse = np.unique(point_ts, return_inverse=True)
    poses = body_to_global(times)[inverse.reshape(-1)]
    return np.einsum("nji,nj->ni", poses[:, :3, :3], in_global - poses[:, :3, 3])


@dataclass
class SweepRays:
    """One lidar sweep as NCore rays, sorted by time: unit directions and distances in the sensor frame."""

    direction: npt.NDArray[np.float32]
    distance_m: npt.NDArray[np.float32]
    timestamp_us: npt.NDArray[np.int64]
    intensity: npt.NDArray[np.float32]
    frame_us: Tuple[int, int]


def sweep_rays(
    lidar: Lidar,
    reference_us: Optional[int],
    imu_to_global: PoseInterpolator,
    imu_to_rig: npt.NDArray[np.float64],
    sensor_to_rig: npt.NDArray[np.float64],
    ego_box: Tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]],
    interval: Tuple[int, int],
    max_range_m: float,
) -> Optional[SweepRays]:
    """The rays of one sweep in the window, ``None`` if fewer than ``MIN_POINTS_PER_SWEEP`` are left.

    :param lidar: The sweep, its points in the IMU frame.
    :param reference_us: Time the points are motion compensated to, ``None`` if each point is in the IMU frame at its
        own time stamp.
    :param imu_to_global: Poses of the IMU frame in the global frame.
    :param imu_to_rig: ``imu -> rig`` as a 4x4 matrix.
    :param sensor_to_rig: ``sensor -> rig`` of the exported lidar as a 4x4 matrix.
    :param ego_box: Centre and half extents of the padded ego box in the rig frame; points inside are dropped.
    :param interval: The exported window ``[start, end]`` in microseconds; points outside are dropped.
    :param max_range_m: Points farther from the sensor are dropped.
    :return: The rays, or ``None``.
    """
    xyz = np.asarray(lidar.xyz, dtype=np.float64)
    point_ts = lidar.timestamps
    if point_ts is None:
        assert reference_us is not None, "a sweep without per-point time stamps needs its compensation time"
        point_ts = np.full(len(xyz), reference_us, dtype=np.int64)
    elif reference_us is not None:
        xyz = uncompensate(xyz, point_ts, reference_us, imu_to_global)
    intensity = lidar.intensity
    intensity = np.zeros(len(xyz), np.float32) if intensity is None else np.asarray(intensity, np.float32) / 255.0

    xyz_rig = xyz @ imu_to_rig[:3, :3].T + imu_to_rig[:3, 3]
    points = (xyz_rig - sensor_to_rig[:3, 3]) @ sensor_to_rig[:3, :3]  # rig -> sensor
    distance = np.linalg.norm(points, axis=1)
    keep = ~np.all(np.abs(xyz_rig - ego_box[0]) < ego_box[1], axis=1)
    keep &= (distance > MIN_LIDAR_RANGE_M) & (distance < max_range_m)
    keep &= (point_ts >= interval[0]) & (point_ts <= interval[1])
    if keep.sum() < MIN_POINTS_PER_SWEEP:
        return None
    order = np.flatnonzero(keep)[np.argsort(point_ts[keep], kind="stable")]
    points, distance, point_ts, intensity = points[order], distance[order], point_ts[order], intensity[order]
    direction = (points / distance[:, None]).astype(np.float32)
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    frame_start = max(min(lidar.timestamp.time_us, int(point_ts[0])), interval[0])
    frame_end = min(max(lidar.timestamp_end.time_us, int(point_ts[-1])), interval[1])
    return SweepRays(direction, distance.astype(np.float32), point_ts, intensity, (frame_start, frame_end))


def _matrices(poses: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """``[n, 7]`` poses, indexed by :class:`~py123d.geometry.PoseSE3Index`, as ``[n, 4, 4]`` matrices."""
    matrices = np.tile(np.eye(4), (len(poses), 1, 1))
    matrices[:, :3, :3] = get_rotation_matrices_from_quaternion_array(poses[:, PoseSE3Index.QUATERNION])
    matrices[:, :3, 3] = poses[:, PoseSE3Index.XYZ]
    return matrices


def _selected(requested: Optional[List[str]], available: List[str], kind: str) -> List[str]:
    """The sensors to export: all of the log's for ``None``; an id the log does not have is an error."""
    if requested is None:
        return available
    unknown = [sensor for sensor in requested if sensor not in available]
    if unknown:
        raise ValueError(f"the log has no {kind} {unknown}; its {kind}s: {available}")
    return list(requested)


def _lidar_tables(log_dir: Path, lidars: List[str]) -> Dict[str, List[str]]:
    """Table stem -> the exported lidars stored in it: all in ``lidar_merged`` if the log has that table, otherwise
    each in its own."""
    if not lidars:
        return {}
    if get_modality_table(log_dir, f"lidar.{MERGED_LIDAR}") is not None:
        return {MERGED_LIDAR: list(lidars)}
    return {lidar: [lidar] for lidar in lidars}


def _sync_ego_times_us(log_dir: Path, key: str) -> Dict[int, int]:
    """Row of the lidar table ``key`` -> time stamp of the ego state on its sync row (of several rows, the first).
    Sweeps that share no sync row with an ego state are not in it."""
    sync = get_sync_table(log_dir)
    ego = get_modality_table(log_dir, EGO_STATE_KEY)
    if ego is None or key not in sync.column_names or EGO_STATE_KEY not in sync.column_names:
        return {}
    ego_ts = ego[f"{EGO_STATE_KEY}.timestamp_us"].to_numpy()
    times: Dict[int, int] = {}
    for lidar_row, ego_row in zip(sync[key].to_pylist(), sync[EGO_STATE_KEY].to_pylist()):
        if lidar_row is not None and ego_row is not None:
            times.setdefault(int(lidar_row), int(ego_ts[ego_row]))
    return times


def _sweep_reference_us(
    table: pa.Table,
    key: str,
    index: int,
    start_us: int,
    end_us: int,
    config: NCoreExportConfig,
    sync_ego_us: Dict[int, int],
) -> Optional[int]:
    """Time the points of a sweep are compensated to, ``None`` if they are not (see ``lidar_compensated_to``).

    :param sync_ego_us: Row of the lidar table -> time stamp of the ego state on its sync row, for ``"ego_state"``.
    :raises ValueError: If the time is that of the sync row's ego state and the sweep has none.
    """
    if config.lidar_compensated_to == "point_time":
        return None
    if config.lidar_compensated_to == "start":
        return start_us
    if config.lidar_compensated_to == "end":
        return end_us
    if config.lidar_compensated_to == "ego_state":
        if index not in sync_ego_us:
            raise ValueError(
                f"{key}: the sweep at {start_us} us shares no sync row with an ego state, so "
                f"lidar_compensated_to='ego_state' cannot give the time its points are compensated to"
            )
        return sync_ego_us[index]
    if f"{key}.kwargs" in table.column_names:
        kwargs = table[f"{key}.kwargs"][index].as_py()
        target_us = None if kwargs is None else json.loads(kwargs).get("target_timestamp_us")
        if target_us is not None:
            return int(target_us)
    return None


def _read_sweep(scene: ArrowSceneAPI, table: pa.Table, stem: str, index: int) -> Optional[Lidar]:
    """The sweep on a row of the table ``lidar.<stem>``, ``None`` if the row has no point cloud.

    Read by its row and not looked up by a time stamp: which of its times a scene finds a sweep by depends on the
    log (its start, or its end where the points are in the pose at the end of the sweep)."""
    metadata = scene.get_modality_metadata(ModalityType.LIDAR, LidarID.from_arbitrary(stem))
    assert metadata is not None, f"lidar.{stem} has a table and no metadata"
    return ArrowLidarReader.read_at_index(index, table, metadata, scene.dataset)


def _sweeps_in_window(table: pa.Table, key: str, interval: Tuple[int, int]) -> List[int]:
    """Rows of a lidar table whose sweep lies in the window, in time order."""
    starts = table[f"{key}.timestamp_us"].to_numpy().astype(np.int64)
    ends = table[f"{key}.end_timestamp_us"].to_numpy().astype(np.int64)
    return [int(i) for i in np.argsort(starts, kind="stable") if starts[i] >= interval[0] and ends[i] <= interval[1]]


def _check_lidar_tables(
    scene: ArrowSceneAPI,
    log_dir: Path,
    tables: Dict[str, List[str]],
    interval: Tuple[int, int],
    config: NCoreExportConfig,
    sync_ego_us: Dict[str, Dict[int, int]],
) -> None:
    """Fails before anything is written if the first readable sweep of a table can be neither split per sensor nor
    placed in time, or if a sweep in the window lacks the ego state its points are said to be compensated to."""
    for stem, lidars in tables.items():
        key = f"lidar.{stem}"
        table = get_modality_table(log_dir, key)
        indices = _sweeps_in_window(table, key, interval)
        starts = table[f"{key}.timestamp_us"].to_numpy().astype(np.int64)
        ends = table[f"{key}.end_timestamp_us"].to_numpy().astype(np.int64)
        if config.lidar_compensated_to == "ego_state":  # raises for a sweep that shares no sync row with one
            for index in indices:
                _sweep_reference_us(table, key, index, int(starts[index]), int(ends[index]), config, sync_ego_us[stem])
        for index in indices:
            start, end = int(starts[index]), int(ends[index])
            sweep = _read_sweep(scene, table, stem, index)
            if sweep is None:
                continue
            if stem == MERGED_LIDAR and sweep.ids is None and len(sweep.lidar_metadatas) > 1:
                raise ValueError(f"{key} has no per-point lidar ids: its points cannot be split into {lidars}")
            reference_us = _sweep_reference_us(table, key, index, start, end, config, sync_ego_us[stem])
            if sweep.timestamps is None and reference_us is None:
                raise ValueError(
                    f"{key} has no per-point time stamps: set config.lidar_compensated_to to the time its points "
                    f"are motion compensated to ('start' or 'end' of the sweep, or 'ego_state')"
                )
            break


def _pose_rows(ego_ts: npt.NDArray[np.int64], config: NCoreExportConfig) -> npt.NDArray[np.intp]:
    """Rows of the ego states that give the poses of the exported window, in time order: those in the window, of
    several with the same time stamp the first (as :class:`PoseInterpolator` keeps it).

    :raises ValueError: If fewer than two are left: NCore interpolates the trajectory between its poses.
    """
    rows = np.zeros(0, dtype=np.intp)
    if len(ego_ts) > 0:
        window_start = int(ego_ts[0] + config.start_s * 1e6)
        window_end = int(ego_ts[-1]) if config.duration_s is None else int(window_start + config.duration_s * 1e6)
        in_window = np.flatnonzero((ego_ts >= window_start) & (ego_ts <= window_end))
        rows = in_window[np.unique(ego_ts[in_window], return_index=True)[1]]
    if len(rows) < 2:  # noqa: PLR2004
        span_s = (int(ego_ts[-1]) - int(ego_ts[0])) / 1e6 if len(ego_ts) > 0 else 0.0
        raise ValueError(
            f"the window start_s={config.start_s:g}, duration_s={config.duration_s} holds {len(rows)} of the log's "
            f"{len(ego_ts)} ego states (those with the same time stamp count once), and an export needs at least "
            f"two; the log's ego states span {span_s:g} s"
        )
    return rows


def export_log_to_ncore(log_dir: Path, output_dir: Path, config: NCoreExportConfig) -> Path:
    """Export a 123D log, or the window of it that ``config`` selects, as an NCore V4 sequence.

    :param log_dir: The 123D log: ``<logs root>/<split>/<log>``.
    :param output_dir: The sequence is written to ``<output_dir>/<sequence id>/``.
    :param config: What to export and how.
    :return: The sequence JSON, the dataset path NuRec takes.
    """
    log_dir = Path(log_dir)
    scene = ArrowSceneAPI(log_dir)
    camera_metadata = {metadata.camera_id.name.lower(): metadata for metadata in scene.get_camera_metadatas().values()}
    lidar_metadata = {metadata.lidar_id.name.lower(): metadata for metadata in scene.get_lidar_metadatas().values()}
    cameras = _selected(config.cameras, sorted(camera_metadata), "camera")
    lidars = _selected(config.lidars, sorted(lidar_metadata), "lidar")
    if config.lidar_compensated_to is not None and config.lidar_compensated_to not in LIDAR_COMPENSATED_TO:
        raise ValueError(
            f"lidar_compensated_to must be one of {LIDAR_COMPENSATED_TO} or None, not {config.lidar_compensated_to!r}"
        )
    if config.camera_timestamp_at not in CAMERA_TIMESTAMP_AT:
        raise ValueError(
            f"camera_timestamp_at must be one of {CAMERA_TIMESTAMP_AT}, not {config.camera_timestamp_at!r}"
        )
    for camera in cameras:
        if not isinstance(camera_metadata[camera], FThetaCameraMetadata):
            raise NotImplementedError(f"camera {camera}: only F-theta cameras are exported")
    has_boxes = (log_dir / "box_detections_se3.arrow").is_file()
    if has_boxes:
        if scene.get_box_detections_se3_metadata() is None:  # e.g. its label class cannot be imported
            raise ValueError("box_detections_se3.arrow cannot be read: see the warning of the scene API above")
        box_table = get_modality_table(log_dir, "box_detections_se3")
        missing = [c for c in BOX_COLUMNS if not all_columns_in_schema(box_table, [f"box_detections_se3.{c}"])]
        if missing:
            raise ValueError(f"box_detections_se3 lacks the columns {missing}; convert the log again")

    # Poses: the ego states of the window, as rig poses re-referenced to the levelled first pose.
    ego_metadata = scene.get_ego_state_se3_metadata()
    ego_size = np.array([ego_metadata.length, ego_metadata.width, ego_metadata.height])
    center_to_imu = ego_metadata.center_to_imu_se3.transformation_matrix
    rig_in_imu = rig_to_imu(ego_metadata.rear_axle_to_imu_se3.transformation_matrix, center_to_imu, ego_metadata.height)
    imu_to_rig = np.linalg.inv(rig_in_imu)
    centre_in_rig = (imu_to_rig @ center_to_imu)[:3, 3]
    ego = get_modality_table(log_dir, EGO_STATE_KEY)
    ego_ts = ego[f"{EGO_STATE_KEY}.timestamp_us"].to_numpy().astype(np.int64)
    imu_to_global = _matrices(ego[f"{EGO_STATE_KEY}.imu_se3"].combine_chunks().values.to_numpy().reshape(-1, 7))
    pose_rows = _pose_rows(ego_ts, config)
    pose_ts = ego_ts[pose_rows]
    rig_to_global = imu_to_global[pose_rows] @ rig_in_imu
    t_start, t_end = int(pose_ts[0]), int(pose_ts[-1])  # the sequence spans the poses, both ends included
    world_to_global = level_world(rig_to_global[0])
    global_to_world = np.linalg.inv(world_to_global)
    lidar_tables = _lidar_tables(log_dir, lidars)
    sync_ego_us = {
        stem: _sync_ego_times_us(log_dir, f"lidar.{stem}") if config.lidar_compensated_to == "ego_state" else {}
        for stem in lidar_tables
    }
    _check_lidar_tables(scene, log_dir, lidar_tables, (t_start, t_end), config, sync_ego_us)

    duration = (t_end - t_start) / 1e6 if config.duration_s is None else config.duration_s
    sequence_id = config.sequence_id or f"{scene.dataset}_{log_dir.name}_s{config.start_s:g}_d{duration:g}"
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
        camera_to_rig = imu_to_rig @ camera_metadata[camera].camera_to_imu_se3.transformation_matrix
        poses.store_static_pose(source_frame_id=camera, target_frame_id="rig", pose=camera_to_rig.astype(np.float32))
    for lidar in lidars:
        lidar_frames[lidar] = lidar_sensor_frame(
            imu_to_rig @ lidar_metadata[lidar].lidar_to_imu_se3.transformation_matrix
        )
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

    corrections = load_color_corrections(config.color_correction) if config.color_correction else None
    for camera in cameras:
        _write_camera(writer, groups, scene, log_dir, camera, (t_start, t_end), config, corrections)
    lidar_geometry = _LidarGeometry(
        imu_to_global=PoseInterpolator(ego_ts, imu_to_global),
        imu_to_rig=imu_to_rig,
        sensor_to_rig=lidar_frames,
        ego_box=(centre_in_rig, ego_size / 2 + EGO_BOX_PADDING_M),
    )
    for stem, stem_lidars in lidar_tables.items():
        _write_lidars(
            writer,
            groups,
            scene,
            log_dir,
            stem,
            stem_lidars,
            lidar_geometry,
            (t_start, t_end),
            config,
            sync_ego_us[stem],
        )

    # NCore expects a (possibly empty) default cuboids component; the labels of the log go into their own component.
    default_cuboids = writer.register_component_writer(
        CuboidsComponent.Writer,
        component_instance_name="default",
        group_name=groups.cuboid_track_observations_component_group,
    )
    default_cuboids.store_observations([])
    lights = _traffic_lights(scene, rig_to_global[:, :2, 3], config)
    light_observations = traffic_light_observations(lights, (t_start, t_end), global_to_world, config)
    if light_observations:
        logger.info(f"cuboids: {len(lights)} traffic lights of the map as boxes of class {config.traffic_light_class}")
    if has_boxes or light_observations:
        observations = (
            _cuboid_observations(scene, log_dir, (t_start, t_end), global_to_world, config) if has_boxes else []
        )
        observations += light_observations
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
    corrections: Optional[Dict[CameraID, ColorCorrection]],
) -> None:
    key = f"camera.{camera}"
    table = get_modality_table(log_dir, key)
    stamps = np.sort(table[f"{key}.timestamp_us"].to_numpy().astype(np.int64))
    component = writer.register_component_writer(
        CameraSensorComponent.Writer, component_instance_name=camera, group_name=groups.camera_component_groups[camera]
    )
    count, unreadable = 0, 0
    for stamp in stamps:
        start, end = camera_frame_interval(int(stamp), config.rolling_shutter_us, config.camera_timestamp_at)
        if start < interval[0] or end > interval[1]:
            continue
        frame = scene.get_camera_at_timestamp(int(stamp), camera, criteria="exact", color_correction=corrections)
        if frame is None:  # a row without image data
            unreadable += 1
            continue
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
    if unreadable:
        logger.warning(f"camera {camera}: {unreadable} frames in the window have no image and are left out")
    logger.info(f"camera {camera}: {count} frames")


@dataclass
class _LidarGeometry:
    imu_to_global: PoseInterpolator
    imu_to_rig: npt.NDArray[np.float64]
    sensor_to_rig: Dict[str, npt.NDArray[np.float64]]
    ego_box: Tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]


def _write_lidars(
    writer: SequenceComponentGroupsWriter,
    groups: ComponentGroupAssignments,
    scene: ArrowSceneAPI,
    log_dir: Path,
    stem: str,
    lidars: List[str],
    geometry: _LidarGeometry,
    interval: Tuple[int, int],
    config: NCoreExportConfig,
    sync_ego_us: Dict[int, int],
) -> None:
    """Writes the lidars stored in the table ``lidar.<stem>``: one sensor, or several merged ones read once a sweep."""
    key = f"lidar.{stem}"
    table = get_modality_table(log_dir, key)
    components = {
        lidar: writer.register_component_writer(
            LidarSensorComponent.Writer, component_instance_name=lidar, group_name=groups.lidar_component_groups[lidar]
        )
        for lidar in lidars
    }
    counts, unreadable, guessed = dict.fromkeys(lidars, 0), 0, False
    for index in _sweeps_in_window(table, key, interval):
        start, end = (
            int(table[f"{key}.timestamp_us"][index].as_py()),
            int(table[f"{key}.end_timestamp_us"][index].as_py()),
        )
        sweep = _read_sweep(scene, table, stem, index)
        if sweep is None:  # a row without point cloud
            unreadable += 1
            continue
        reference_us = _sweep_reference_us(table, key, index, start, end, config, sync_ego_us)
        if sweep.timestamps is None and reference_us is None:
            raise ValueError(f"{key}: a sweep at {start} us has no per-point time stamps; see lidar_compensated_to")
        guessed = guessed or (reference_us is None and config.lidar_compensated_to is None)
        for lidar in lidars:
            if stem != MERGED_LIDAR:
                part = sweep
            elif sweep.ids is None and len(sweep.lidar_metadatas) == 1:
                part = sweep  # a merged table of one sensor
            else:
                part = get_individual_lidar(sweep, LidarID.from_arbitrary(lidar))
            if part is None:
                raise ValueError(f"{key}: the sweep at {start} us cannot be split into {lidar} (no lidar ids)")
            rays = sweep_rays(
                part,
                reference_us,
                geometry.imu_to_global,
                geometry.imu_to_rig,
                geometry.sensor_to_rig[lidar],
                geometry.ego_box,
                interval,
                config.max_range_m,
            )
            if rays is None:
                continue
            components[lidar].store_frame(
                direction=rays.direction,
                timestamp_us=rays.timestamp_us.astype(np.uint64),
                model_element=None,
                distance_m=rays.distance_m[None],
                intensity=rays.intensity[None],
                frame_timestamps_us=np.array(rays.frame_us, dtype=np.uint64),
                generic_data={},
                generic_meta_data={},
            )
            counts[lidar] += 1
    if unreadable:
        logger.warning(f"{key}: {unreadable} sweeps in the window have no point cloud and are left out")
    if guessed:
        logger.warning(
            f"{key}: the log does not say whether its points are motion compensated; they were taken as measured, "
            f"each at its own time stamp. If the log stores them compensated, NCore compensates them a second time: "
            f"set config.lidar_compensated_to to the time they are compensated to ('start', 'end' or 'ego_state'), "
            f"or to 'point_time' to state that they are as measured"
        )
    for lidar, count in counts.items():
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
    unmapped, unreadable = set(), 0
    nurec_names = set(config.cuboid_class_names.values()) | set(NUREC_DEFAULT_CLASS_NAMES.values())
    # per two-wheeler: first centre, first and last time stamp, whether it stayed near the first centre
    two_wheelers: Dict[str, Tuple[npt.NDArray[np.float64], int, int, bool]] = {}
    limit = config.parked_two_wheeler_m
    for timestamp in timestamps.astype(np.int64):
        if not interval[0] <= timestamp < interval[1]:
            continue
        frame = scene.get_box_detections_se3_at_timestamp(int(timestamp), criteria="exact")
        if frame is None:
            unreadable += 1
            continue
        for detection in frame.box_detections:
            box = np.asarray(detection.bounding_box_se3.array, dtype=np.float64)
            attributes = detection.attributes
            token = str(attributes.track_token)
            observation = cuboid_observation(token, attributes.label, box, int(timestamp), global_to_world, config)
            if observation.class_id not in nurec_names:
                unmapped.add(observation.class_id)
            observations.append(observation)
            if limit is not None and attributes.label.to_default() == DefaultBoxDetectionLabel.TWO_WHEELER:
                first, first_us, _, near = two_wheelers.get(
                    token, (box[BoundingBoxSE3Index.XYZ], int(timestamp), int(timestamp), True)
                )
                near = near and bool(np.linalg.norm(box[BoundingBoxSE3Index.XYZ] - first) <= limit)
                two_wheelers[token] = (first, first_us, int(timestamp), near)
    if unreadable:
        logger.warning(f"cuboids: {unreadable} box frames in the window could not be read and are left out")
    if unmapped:
        logger.info(f"cuboids: classes without a NuRec layer (kept, NuRec does not move them): {sorted(unmapped)}")
    min_span_us = config.parked_two_wheeler_min_s * 1e6
    parked = {
        token
        for token, (_, first_us, last_us, near) in two_wheelers.items()
        if near and last_us - first_us >= min_span_us
    }
    if parked:
        logger.info(f"cuboids: {len(parked)} parked two-wheelers left out")
    return [observation for observation in observations if observation.track_id not in parked]
