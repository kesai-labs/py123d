"""Time, calibration, ego motion, motion compensation and box helpers for the Zenseact Open Dataset (ZOD)."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import numpy.typing as npt
from scipy.spatial.transform import Rotation

from py123d.datatypes.sensors.kannala_brandt_camera import KannalaBrandtCameraMetadata, KannalaBrandtDistortion
from py123d.datatypes.sensors.lidar import LidarMergedMetadata, LidarMetadata
from py123d.datatypes.sensors.pinhole_camera import PinholeIntrinsics
from py123d.datatypes.sensors.radar import RadarMetadata
from py123d.datatypes.vehicle_state.dynamic_state import DynamicStateSE3
from py123d.geometry import BoundingBoxSE3Index, PoseSE3, Vector3D
from py123d.geometry.transform import rel_to_abs_se3_array
from py123d.geometry.utils.rotation_utils import normalize_quaternion_array
from py123d.parser.registry import ZodBoxDetectionLabel
from py123d.parser.zod.utils.zod_constants import (
    ZOD_BOX_DETECTION_CLASS_FALLBACK,
    ZOD_BOX_DETECTION_LABELS,
    ZOD_CAMERA_ID,
    ZOD_LIDAR_DIODE_RANGES,
    ZOD_MAX_BOX_RANGE_M,
    ZOD_MAX_POSE_EXTRAPOLATION_US,
    ZOD_RADAR_ID,
    ZOD_RADAR_NAME,
)

logger = logging.getLogger(__name__)

_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


def read_json(path: Union[str, Path]) -> Any:
    with open(path, "r") as f:
        return json.load(f)


def zod_time_to_us(time_str: str) -> int:
    """Converts a ZOD UTC time string (e.g. ``2020-11-21T09:44:55.445654Z``) to epoch microseconds, exactly."""
    time_format = "%Y-%m-%dT%H:%M:%S.%f%z" if "." in time_str else "%Y-%m-%dT%H:%M:%S%z"
    return (datetime.strptime(time_str, time_format) - _EPOCH) // timedelta(microseconds=1)


def zod_scan_time_us(scan_path: Union[str, Path]) -> int:
    """The time of a lidar scan, from its file name ``<frame id>_<vehicle>_<UTC time>.npy``, in epoch microseconds.

    The per-point timestamps of the scan are relative to this time (devkit ``LidarData.from_npy``).
    """
    return zod_time_to_us(Path(scan_path).stem.split("_")[-1])


def zod_lidar_to_ego_matrix(calibration: Dict[str, Any]) -> npt.NDArray[np.float64]:
    """The 4x4 pose of the lidar (VLS-128) frame in the reference frame, from a ``calibration.json`` dictionary."""
    return np.array(calibration["FC"]["lidar_extrinsics"], dtype=np.float64)


def zod_lidar_merged_metadata(lidar_to_ego: npt.NDArray[np.float64]) -> LidarMergedMetadata:
    """The merged metadata of the three Velodynes of a frame.

    ZOD gives the points of all three lidars in the VLS-128 frame and publishes no extrinsics of the VLP-16s, so all
    three carry the VLS-128 extrinsic.
    """
    lidar_to_imu_se3 = PoseSE3.from_transformation_matrix(lidar_to_ego)
    return LidarMergedMetadata(
        {
            lidar_id: LidarMetadata(lidar_name=lidar_name, lidar_id=lidar_id, lidar_to_imu_se3=lidar_to_imu_se3)
            for lidar_id, lidar_name, _, _ in ZOD_LIDAR_DIODE_RANGES
        }
    )


def zod_camera_metadata(calibration: Dict[str, Any], camera_name: str) -> KannalaBrandtCameraMetadata:
    """The metadata of the front camera from a ``calibration.json`` dictionary.

    ZOD's front camera has the Kannala-Brandt model (``FC.camera_type`` "kannala"): ``FC.intrinsics`` is a 3x4 camera
    matrix, ``FC.distortion`` the four coefficients of theta^3..theta^9 and ``FC.extrinsics`` the camera pose
    (x right, y down, z forward) in the reference frame (devkit ``zod/data_classes/calibration.py``, projection in
    ``zod/utils/geometry.py`` ``project_3d_to_2d_kannala``).
    """
    front = calibration["FC"]
    camera_type = front.get("camera_type", "kannala")
    assert camera_type == "kannala", f"Unsupported ZOD camera type {camera_type}."
    camera_matrix = np.asarray(front["intrinsics"], dtype=np.float64)
    width, height = (int(value) for value in front["image_dimensions"])
    return KannalaBrandtCameraMetadata(
        camera_name=camera_name,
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
    """The metadata of the front radar from a ``calibration.json`` dictionary, None if it has no radar extrinsics
    (ZOD Frames). ``FC.radar_extrinsics`` is the radar pose in the reference frame (devkit
    ``zod/data_classes/calibration.py``)."""
    radar_extrinsics = calibration["FC"].get("radar_extrinsics")
    if radar_extrinsics is None:
        return None
    return RadarMetadata(
        radar_name=ZOD_RADAR_NAME,
        radar_id=ZOD_RADAR_ID,
        radar_to_imu_se3=PoseSE3.from_transformation_matrix(np.asarray(radar_extrinsics, dtype=np.float64)),
    )


def epoch_to_us(values: npt.NDArray) -> npt.NDArray[np.int64]:
    """Epoch times in seconds, microseconds or nanoseconds to microseconds, by their magnitude (times since 2001)."""
    values = np.asarray(values)
    if values.size == 0:
        return values.astype(np.int64)
    magnitude = float(np.nanmax(np.abs(values)))
    if magnitude > 1e17:  # nanoseconds
        return (values.astype(np.int64) + 500) // 1000
    if magnitude > 1e14:  # microseconds
        return values.astype(np.int64)
    return np.round(values.astype(np.float64) * 1e6).astype(np.int64)  # seconds


def nearest_assignment(
    row_times_us: npt.NDArray[np.int64], sample_times_us: npt.NDArray[np.int64], tolerance_us: int
) -> Dict[int, int]:
    """Assigns to each row the nearest sample within ``tolerance_us``, each sample to at most one row.

    Used to place asynchronous streams (camera, radar, vehicle signals) into the rows of a synchronized log.

    :return: Mapping of row index to sample index.
    """
    row_times_us = np.asarray(row_times_us, dtype=np.int64)
    sample_times_us = np.asarray(sample_times_us, dtype=np.int64)
    assignment: Dict[int, int] = {}
    if len(row_times_us) == 0 or len(sample_times_us) == 0:
        return assignment
    order = np.argsort(sample_times_us, kind="stable")
    sorted_times = sample_times_us[order]
    used = set()
    for row, row_time in enumerate(row_times_us):
        position = int(np.searchsorted(sorted_times, row_time))
        candidates = [c for c in (position - 1, position) if 0 <= c < len(sorted_times)]
        best = min(candidates, key=lambda c: abs(int(sorted_times[c]) - int(row_time)))
        if abs(int(sorted_times[best]) - int(row_time)) <= tolerance_us and int(order[best]) not in used:
            assignment[row] = int(order[best])
            used.add(int(order[best]))
    return assignment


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
    """The ego poses of a ZOD frame (``ego_motion.json``): poses of the reference frame in a local frame.

    Poses between two samples are interpolated with SLERP of the rotation and linear interpolation of the
    translation, as the devkit does (``EgoMotion.get_poses``). Before the first and after the last sample, the motion
    of the nearest interval is continued for at most ``max_extrapolation_us``.
    """

    def __init__(
        self,
        timestamps_us: npt.NDArray[np.int64],
        poses: npt.NDArray[np.float64],
        max_extrapolation_us: int = ZOD_MAX_POSE_EXTRAPOLATION_US,
    ) -> None:
        order = np.argsort(timestamps_us, kind="stable")
        timestamps_us, first_index = np.unique(np.asarray(timestamps_us, dtype=np.int64)[order], return_index=True)
        poses = np.asarray(poses, dtype=np.float64)[order][first_index]
        assert len(timestamps_us) >= 2, "ZOD ego motion needs at least two poses."
        self._timestamps_us = timestamps_us
        self._translations = poses[:, :3, 3]
        self._rotations = Rotation.from_matrix(poses[:, :3, :3])
        # Rotation from each sample to the next, as a rotation vector in the frame of the earlier sample.
        self._interval_rotvecs = (self._rotations[:-1].inv() * self._rotations[1:]).as_rotvec()
        self._max_extrapolation_us = max_extrapolation_us

    @classmethod
    def from_json(cls, path: Union[str, Path], **kwargs: Any) -> ZodEgoMotion:
        data = read_json(path)
        # Epoch seconds as float64: rounding to microseconds recovers the times of the file names exactly.
        timestamps_us = np.round(np.asarray(data["timestamps"], dtype=np.float64) * 1e6).astype(np.int64)
        return cls(timestamps_us, np.asarray(data["poses"], dtype=np.float64), **kwargs)

    @property
    def timestamps_us(self) -> npt.NDArray[np.int64]:
        return self._timestamps_us

    def _interval_and_fraction(
        self, timestamps_us: npt.NDArray[np.int64]
    ) -> Tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]]:
        timestamps_us = np.asarray(timestamps_us, dtype=np.int64)
        first, last = int(self._timestamps_us[0]), int(self._timestamps_us[-1])
        if len(timestamps_us) > 0:
            earliest, latest = int(timestamps_us.min()), int(timestamps_us.max())
            assert earliest >= first - self._max_extrapolation_us and latest <= last + self._max_extrapolation_us, (
                f"Times [{earliest}, {latest}] us lie more than {self._max_extrapolation_us} us outside the ego "
                f"poses [{first}, {last}] us."
            )
        interval = np.searchsorted(self._timestamps_us, timestamps_us, side="right") - 1
        interval = np.clip(interval, 0, len(self._timestamps_us) - 2)
        start = self._timestamps_us[interval]
        duration = self._timestamps_us[interval + 1] - start
        fraction = (timestamps_us - start) / duration  # < 0 or > 1 outside the samples: extrapolation
        return interval, fraction

    def poses_at(self, timestamps_us: npt.NDArray[np.int64]) -> npt.NDArray[np.float64]:
        """The (N, 4, 4) poses at the given times in microseconds."""
        interval, fraction = self._interval_and_fraction(np.atleast_1d(timestamps_us))
        rotations = self._rotations[interval] * Rotation.from_rotvec(
            fraction[:, None] * self._interval_rotvecs[interval]
        )
        translations = self._translations[interval] + fraction[:, None] * (
            self._translations[interval + 1] - self._translations[interval]
        )
        poses = np.tile(np.eye(4, dtype=np.float64), (len(interval), 1, 1))
        poses[:, :3, :3] = rotations.as_matrix()
        poses[:, :3, 3] = translations
        return poses

    def pose_at(self, timestamp_us: int) -> npt.NDArray[np.float64]:
        """The 4x4 pose at the given time in microseconds."""
        return self.poses_at(np.array([timestamp_us], dtype=np.int64))[0]

    def dynamic_state_at(self, timestamp_us: int, half_window_us: int) -> DynamicStateSE3:
        """Velocity, acceleration and angular velocity in the reference frame at a time, from central differences of
        the poses over +-``half_window_us`` (one-sided at the ends of the poses). The acceleration excludes gravity."""
        first, last = int(self._timestamps_us[0]), int(self._timestamps_us[-1])
        t0 = max(timestamp_us - half_window_us, first)
        t2 = min(timestamp_us + half_window_us, last)
        pose_0, pose_1, pose_2 = self.poses_at(np.array([t0, timestamp_us, t2], dtype=np.int64))
        h1, h2 = (timestamp_us - t0) / 1e6, (t2 - timestamp_us) / 1e6
        rotation_1 = pose_1[:3, :3]

        velocity = np.zeros(3, dtype=np.float64)
        angular_velocity = np.zeros(3, dtype=np.float64)
        acceleration = np.zeros(3, dtype=np.float64)
        if h1 + h2 > 0.0:
            velocity = rotation_1.T @ (pose_2[:3, 3] - pose_0[:3, 3]) / (h1 + h2)
            # Rotation from t0 to t2 as a rotation vector in the frame at t0, expressed in the frame at t1.
            rotvec = Rotation.from_matrix(pose_0[:3, :3].T @ pose_2[:3, :3]).as_rotvec()
            angular_velocity = rotation_1.T @ pose_0[:3, :3] @ rotvec / (h1 + h2)
        if h1 > 0.0 and h2 > 0.0:
            acceleration_global = (
                2.0 * ((pose_2[:3, 3] - pose_1[:3, 3]) / h2 - (pose_1[:3, 3] - pose_0[:3, 3]) / h1) / (h1 + h2)
            )
            acceleration = rotation_1.T @ acceleration_global
        return DynamicStateSE3(
            velocity=Vector3D(*velocity),
            acceleration=Vector3D(*acceleration),
            angular_velocity=Vector3D(*angular_velocity),
        )


def motion_compensate_points(
    points_lidar: npt.NDArray[np.floating],
    point_timestamps_us: npt.NDArray[np.int64],
    lidar_to_ego: npt.NDArray[np.float64],
    ego_motion: ZodEgoMotion,
    target_timestamp_us: int,
) -> npt.NDArray[np.float64]:
    """Moves lidar points measured at their own times into the reference frame at ``target_timestamp_us``.

    Pointwise compensation as in the devkit (``motion_compensate_pointwise``): a point ``p`` in the lidar frame measured
    at time ``t`` becomes ``inv(T(target)) @ T(t) @ T_lidar_to_ego @ p``, with ``T`` the ego poses. Unlike the devkit, the
    result stays in the reference frame.

    :return: (N, 3) float64 points in the reference frame at the target time.
    """
    points_lidar = np.asarray(points_lidar, dtype=np.float64)
    unique_timestamps_us, inverse = np.unique(np.asarray(point_timestamps_us, dtype=np.int64), return_inverse=True)
    target_inverse = np.linalg.inv(ego_motion.pose_at(target_timestamp_us))
    transforms = target_inverse[None] @ ego_motion.poses_at(unique_timestamps_us) @ lidar_to_ego[None]
    rotations = transforms[inverse, :3, :3]
    translations = transforms[inverse, :3, 3]
    return np.einsum("nij,nj->ni", rotations, points_lidar) + translations


def zod_box_label(object_class: str, object_type: Optional[str]) -> ZodBoxDetectionLabel:
    """The label of a ZOD object from its ``class`` and ``type`` properties."""
    label = ZOD_BOX_DETECTION_LABELS.get((object_class, object_type))
    if label is None:
        label = ZOD_BOX_DETECTION_CLASS_FALLBACK.get(object_class, ZodBoxDetectionLabel.INCONCLUSIVE)
        logger.warning(f"Unknown ZOD object class/type ({object_class}, {object_type}), labeled {label.name}.")
    return label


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

    :param objects: The list of objects of ``object_detection.json``.
    :param lidar_to_ego: 4x4 pose of the lidar frame in the reference frame.
    :param ego_to_global: 4x4 ego pose at the keyframe.
    :return: The boxes (indexed by :class:`BoundingBoxSE3Index`), their labels and track tokens (annotation uuids).
    """
    rows: List[npt.NDArray[np.float64]] = []
    labels: List[ZodBoxDetectionLabel] = []
    tokens: List[str] = []
    num_invalid = 0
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
            num_invalid += 1
            continue
        rows.append(row)
        labels.append(zod_box_label(properties["class"], properties.get("type")))
        tokens.append(str(properties["annotation_uuid"]))
    if num_invalid > 0:
        logger.debug(f"Skipped {num_invalid} ZOD boxes with invalid values.")

    boxes = np.zeros((len(rows), len(BoundingBoxSE3Index)), dtype=np.float64)
    if len(rows) == 0:
        return boxes, labels, tokens
    boxes[:] = np.stack(rows)
    boxes[:, BoundingBoxSE3Index.QUATERNION] = normalize_quaternion_array(boxes[:, BoundingBoxSE3Index.QUATERNION])

    # Lidar frame at the keyframe -> reference frame -> global frame.
    lidar_to_global = PoseSE3.from_transformation_matrix(ego_to_global @ lidar_to_ego)
    boxes[:, BoundingBoxSE3Index.SE3] = rel_to_abs_se3_array(lidar_to_global, boxes[:, BoundingBoxSE3Index.SE3])
    return boxes, labels, tokens
