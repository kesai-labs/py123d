"""Time, calibration, ego motion, motion compensation and box helpers for the Zenseact Open Dataset (ZOD)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import numpy.typing as npt

from py123d.datatypes.sensors.kannala_brandt_camera import KannalaBrandtCameraMetadata, KannalaBrandtDistortion
from py123d.datatypes.sensors.lidar import LidarID, LidarMergedMetadata, LidarMetadata, LidarPointsPosedAt
from py123d.datatypes.sensors.pinhole_camera import PinholeIntrinsics
from py123d.datatypes.sensors.radar import RadarMetadata
from py123d.geometry import BoundingBoxSE3Index, PoseSE3
from py123d.geometry.transform import rel_to_abs_se3_array
from py123d.geometry.utils.rotation_utils import (
    get_quaternion_array_from_rotation_matrices,
    get_rotation_matrices_from_quaternion_array,
    normalize_quaternion_array,
    slerp_quaternion_arrays,
)
from py123d.parser.registry import ZodBoxDetectionLabel
from py123d.parser.zod.utils.zod_constants import (
    ZOD_BOX_DETECTION_LABELS,
    ZOD_CAMERA_ID,
    ZOD_LIDAR_DIODE_RANGES,
    ZOD_LIDAR_SWEEP_PERIOD_US,
    ZOD_MAX_BOX_RANGE_M,
    ZOD_MAX_POSE_EXTRAPOLATION_US,
    ZOD_RADAR_ID,
    ZOD_RADAR_NAME,
)

_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


def read_json(path: Union[str, Path]) -> Any:
    with open(path, "r") as f:
        return json.load(f)


def zod_time_to_us(time_str: str) -> int:
    """Converts a ZOD UTC time string (e.g. ``2020-11-21T09:44:55.445654Z``) to epoch microseconds, exactly."""
    time_format = "%Y-%m-%dT%H:%M:%S.%f%z" if "." in time_str else "%Y-%m-%dT%H:%M:%S%z"
    return (datetime.strptime(time_str, time_format) - _EPOCH) // timedelta(microseconds=1)


def zod_scan_time_us(path: Union[str, Path]) -> int:
    """The time of a lidar scan or image, from its file name ``<id>_<vehicle>_<UTC time>.<ext>``, in epoch
    microseconds. The per-point timestamps of a scan are relative to this time (devkit ``LidarData.from_npy``)."""
    return zod_time_to_us(Path(path).stem.split("_")[-1])


def zod_lidar_to_ego_matrix(calibration: Dict[str, Any]) -> npt.NDArray[np.float64]:
    """The 4x4 pose of the lidar (VLS-128) frame in the reference frame, from a ``calibration.json`` dictionary."""
    return np.array(calibration["FC"]["lidar_extrinsics"], dtype=np.float64)


def zod_lidar_merged_metadata(lidar_to_ego: npt.NDArray[np.float64]) -> LidarMergedMetadata:
    """The merged metadata of the three Velodynes. ZOD gives the points of all three in the VLS-128 frame and publishes
    no extrinsics of the VLP-16s, so all three carry the VLS-128 extrinsic."""
    lidar_to_imu_se3 = PoseSE3.from_transformation_matrix(lidar_to_ego)
    return LidarMergedMetadata(
        {
            # every scan is moved into the pose of its sweep time (zod_sensor_io), its sync row's ego state
            lidar_id: LidarMetadata(
                lidar_name=lidar_name,
                lidar_id=lidar_id,
                lidar_to_imu_se3=lidar_to_imu_se3,
                points_posed_at=LidarPointsPosedAt.SYNC_EGO_STATE,
                sweep_period_us=ZOD_LIDAR_SWEEP_PERIOD_US,
                extrinsic_is_known=lidar_id == LidarID.LIDAR_TOP,
            )
            for lidar_id, lidar_name, _, _ in ZOD_LIDAR_DIODE_RANGES
        }
    )


def zod_camera_metadata(calibration: Dict[str, Any]) -> KannalaBrandtCameraMetadata:
    """The metadata of the front camera from a ``calibration.json`` dictionary: ``FC.intrinsics`` (3x4 camera matrix),
    ``FC.distortion`` (the coefficients of theta^3..theta^9) and ``FC.extrinsics`` (the camera pose, x right, y down,
    z forward, in the reference frame), devkit ``zod/data_classes/calibration.py`` and ``zod/utils/geometry.py``."""
    front = calibration["FC"]
    camera_matrix = np.asarray(front["intrinsics"], dtype=np.float64)
    width, height = (int(value) for value in front["image_dimensions"])
    return KannalaBrandtCameraMetadata(
        camera_name="front_blur",
        camera_id=ZOD_CAMERA_ID,
        intrinsics=PinholeIntrinsics(
            fx=camera_matrix[0, 0], fy=camera_matrix[1, 1], cx=camera_matrix[0, 2], cy=camera_matrix[1, 2]
        ),
        distortion=KannalaBrandtDistortion(*np.asarray(front["distortion"], dtype=np.float64)),
        width=width,
        height=height,
        camera_to_imu_se3=PoseSE3.from_transformation_matrix(np.asarray(front["extrinsics"], dtype=np.float64)),
    )


def zod_radar_metadata(calibration: Dict[str, Any]) -> Optional[RadarMetadata]:
    """The metadata of the front radar from a ``calibration.json`` dictionary: ``FC.radar_extrinsics`` is the radar
    pose in the reference frame (devkit ``Calibration.from_dict``); None without it (ZOD Frames)."""
    radar_extrinsics = calibration["FC"].get("radar_extrinsics")
    if radar_extrinsics is None:
        return None
    return RadarMetadata(
        radar_name=ZOD_RADAR_NAME,
        radar_id=ZOD_RADAR_ID,
        radar_to_imu_se3=PoseSE3.from_transformation_matrix(np.asarray(radar_extrinsics, dtype=np.float64)),
    )


def zod_diode_to_lidar_ids_and_channels(
    diode_index: npt.NDArray[np.integer],
) -> Tuple[npt.NDArray[np.uint8], npt.NDArray[np.uint8]]:
    """Splits the 1-based diode index of ZOD points into the 123D lidar id and the 0-based channel of that lidar."""
    diode_index = np.asarray(diode_index, dtype=np.int64)
    top_lidar_id, _, top_first, _ = ZOD_LIDAR_DIODE_RANGES[0]
    lidar_ids = np.full(len(diode_index), int(top_lidar_id), dtype=np.uint8)
    channels = np.clip(diode_index - top_first, 0, 255).astype(np.uint8)
    for lidar_id, _, first, _ in ZOD_LIDAR_DIODE_RANGES[1:]:  # ascending ranges: a later range overrides
        mask = diode_index >= first
        lidar_ids[mask] = int(lidar_id)
        channels[mask] = np.clip(diode_index[mask] - first, 0, 255)
    return lidar_ids, channels


class ZodEgoMotion:
    """The ego poses of a ZOD entry (``ego_motion.json``): poses of the reference frame in a local frame.

    Poses between two samples are interpolated with SLERP of the rotation and linear interpolation of the
    translation, as the devkit does (``EgoMotion.get_poses``). Before the first and after the last sample, the motion
    of the nearest interval is continued for at most ``ZOD_MAX_POSE_EXTRAPOLATION_US``.
    """

    def __init__(self, timestamps_us: npt.NDArray[np.int64], poses: npt.NDArray[np.float64]) -> None:
        order = np.argsort(timestamps_us, kind="stable")
        timestamps_us, first_index = np.unique(np.asarray(timestamps_us, dtype=np.int64)[order], return_index=True)
        poses = np.asarray(poses, dtype=np.float64)[order][first_index]
        assert len(timestamps_us) >= 2, "ZOD ego motion needs at least two poses."
        self.timestamps_us = timestamps_us
        self._translations = poses[:, :3, 3]
        self._quaternions = get_quaternion_array_from_rotation_matrices(poses[:, :3, :3])

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> ZodEgoMotion:
        data = read_json(path)
        # Epoch seconds as float64: rounding to microseconds recovers the times of the file names exactly.
        timestamps_us = np.round(np.asarray(data["timestamps"], dtype=np.float64) * 1e6).astype(np.int64)
        return cls(timestamps_us, np.asarray(data["poses"], dtype=np.float64))

    def poses_at(self, timestamps_us: npt.NDArray[np.int64]) -> npt.NDArray[np.float64]:
        """The (N, 4, 4) poses at the given times in microseconds."""
        timestamps_us = np.atleast_1d(np.asarray(timestamps_us, dtype=np.int64))
        first, last = int(self.timestamps_us[0]), int(self.timestamps_us[-1])
        assert (
            timestamps_us.min() >= first - ZOD_MAX_POSE_EXTRAPOLATION_US
            and timestamps_us.max() <= last + ZOD_MAX_POSE_EXTRAPOLATION_US
        ), (
            f"Times [{timestamps_us.min()}, {timestamps_us.max()}] us lie too far outside the ego poses [{first}, {last}]."
        )
        interval = np.clip(
            np.searchsorted(self.timestamps_us, timestamps_us, side="right") - 1, 0, len(self.timestamps_us) - 2
        )
        start = self.timestamps_us[interval]
        fraction = (timestamps_us - start) / (self.timestamps_us[interval + 1] - start)  # outside [0, 1]: extrapolation
        poses = np.tile(np.eye(4, dtype=np.float64), (len(interval), 1, 1))
        poses[:, :3, :3] = get_rotation_matrices_from_quaternion_array(
            slerp_quaternion_arrays(self._quaternions[interval], self._quaternions[interval + 1], fraction)
        )
        poses[:, :3, 3] = self._translations[interval] + fraction[:, None] * (
            self._translations[interval + 1] - self._translations[interval]
        )
        return poses

    def pose_at(self, timestamp_us: int) -> npt.NDArray[np.float64]:
        """The 4x4 pose at the given time in microseconds."""
        return self.poses_at(np.array([timestamp_us], dtype=np.int64))[0]


def motion_compensate_scan(
    points_lidar: npt.NDArray[np.floating],
    lidar_to_ego: npt.NDArray[np.float64],
    ego_motion: ZodEgoMotion,
    scan_timestamp_us: int,
    target_timestamp_us: int,
) -> npt.NDArray[np.float64]:
    """Moves the points of a ZOD scan compensated to its file-name time (``is_compensated`` true: Sequences and Drives)
    from the lidar frame at that time into the reference frame at ``target_timestamp_us``.

    The whole scan moves rigidly, as the devkit's ``motion_compensate_scanwise`` does: a point ``p`` becomes
    ``inv(T(target)) @ T(scan) @ T_lidar_to_ego @ p``, with ``T`` the ego poses. Unlike the devkit, the result stays in
    the reference frame.

    :return: (N, 3) float64 points in the reference frame at the target time.
    """
    points_lidar = np.asarray(points_lidar, dtype=np.float64)
    transform = (
        np.linalg.inv(ego_motion.pose_at(target_timestamp_us)) @ ego_motion.pose_at(scan_timestamp_us) @ lidar_to_ego
    )
    return points_lidar @ transform[:3, :3].T + transform[:3, 3]


def motion_compensate_points(
    points_lidar: npt.NDArray[np.floating],
    point_timestamps_us: npt.NDArray[np.int64],
    lidar_to_ego: npt.NDArray[np.float64],
    ego_motion: ZodEgoMotion,
    target_timestamp_us: int,
) -> npt.NDArray[np.float64]:
    """Moves the points of a ZOD scan that is not compensated (``is_compensated`` false: Frames), each in the lidar
    frame at its own time, into the reference frame at ``target_timestamp_us``.

    Pointwise compensation as the devkit's ``motion_compensate_pointwise``: a point ``p`` measured at time ``t``
    becomes ``inv(T(target)) @ T(t) @ T_lidar_to_ego @ p``, with ``T`` the ego poses. Unlike the devkit, the result
    stays in the reference frame.

    :return: (N, 3) float64 points in the reference frame at the target time.
    """
    points_lidar = np.asarray(points_lidar, dtype=np.float64)
    unique_timestamps_us, inverse = np.unique(np.asarray(point_timestamps_us, dtype=np.int64), return_inverse=True)
    target_inverse = np.linalg.inv(ego_motion.pose_at(target_timestamp_us))
    transforms = target_inverse[None] @ ego_motion.poses_at(unique_timestamps_us) @ lidar_to_ego[None]
    return np.einsum("nij,nj->ni", transforms[inverse, :3, :3], points_lidar) + transforms[inverse, :3, 3]


def zod_objects_to_boxes(
    objects: List[Dict[str, Any]],
    lidar_to_ego: npt.NDArray[np.float64],
    ego_to_global: npt.NDArray[np.float64],
) -> Tuple[npt.NDArray[np.float64], List[ZodBoxDetectionLabel], List[str]]:
    """Converts the 3D objects of ``object_detection.json`` into a (N, 10) box array in the global frame.

    The boxes are given in the lidar frame at the keyframe (devkit ``ObjectAnnotation.from_dict``: ``frame=
    Lidar.VELODYNE``), with center ``location_3d``, extent (length along the box x axis, width, height) and the
    orientation quaternion ``orientation_3d_q{w,x,y,z}`` (devkit ``Box3D``). Objects without ``location_3d`` have only a
    2D box and are skipped, as are objects with non-finite or non-positive values or a center beyond
    ``ZOD_MAX_BOX_RANGE_M`` (annotation errors).

    :return: The boxes (indexed by :class:`BoundingBoxSE3Index`), their labels and track tokens (annotation uuids).
    """
    rows: List[npt.NDArray[np.float64]] = []
    labels: List[ZodBoxDetectionLabel] = []
    tokens: List[str] = []
    for zod_object in objects:
        properties = zod_object["properties"]
        if "location_3d" not in properties:
            continue
        row = np.array(
            [
                *properties["location_3d"]["coordinates"],
                properties["orientation_3d_qw"],
                properties["orientation_3d_qx"],
                properties["orientation_3d_qy"],
                properties["orientation_3d_qz"],
                properties["size_3d_length"],
                properties["size_3d_width"],
                properties["size_3d_height"],
            ],
            dtype=np.float64,
        )
        valid = (
            np.all(np.isfinite(row))
            and np.all(row[BoundingBoxSE3Index.EXTENT] > 0.0)
            and np.linalg.norm(row[BoundingBoxSE3Index.QUATERNION]) > 0.5
            and np.hypot(row[BoundingBoxSE3Index.X], row[BoundingBoxSE3Index.Y]) <= ZOD_MAX_BOX_RANGE_M
        )
        if not valid:
            continue
        rows.append(row)
        label_key = (properties["class"], properties.get("type"))
        labels.append(ZOD_BOX_DETECTION_LABELS.get(label_key, ZodBoxDetectionLabel.INCONCLUSIVE))
        tokens.append(str(properties["annotation_uuid"]))

    boxes = np.zeros((len(rows), len(BoundingBoxSE3Index)), dtype=np.float64)
    if len(rows) == 0:
        return boxes, labels, tokens
    boxes[:] = np.stack(rows)
    boxes[:, BoundingBoxSE3Index.QUATERNION] = normalize_quaternion_array(boxes[:, BoundingBoxSE3Index.QUATERNION])
    # Lidar frame at the keyframe -> reference frame -> global frame.
    lidar_to_global = PoseSE3.from_transformation_matrix(ego_to_global @ lidar_to_ego)
    boxes[:, BoundingBoxSE3Index.SE3] = rel_to_abs_se3_array(lidar_to_global, boxes[:, BoundingBoxSE3Index.SE3])
    return boxes, labels, tokens
