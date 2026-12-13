"""TruckDrive on-disk point cloud loaders for py123d path-based lidar I/O."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np

from py123d.datatypes import LidarFeature, LidarID, LidarMetadata
from py123d.geometry import PoseSE3
from py123d.geometry.transform import reframe_points_3d_array
from py123d.parser.truckdrive.truckdrive_constants import AEVA_INTENSITY_DB_STEP, AEVA_LIDAR_ID
from py123d.parser.truckdrive.utils.truckdrive_helper import parse_synced_filename

_AEVA_JOINT_PATH_MARKER = "lidar/aeva/joint_lidars/points"
_OUSTER_PATH_MARKER = "lidar/ouster/"


def _file_time_ns(bin_path: Path) -> int:
    """The time of a sweep in nanoseconds since the start of the scene, from its file name ``<sync_id>_<time_ns>``.

    The per-point times of the files are offsets from this time. The trajectory (and so the timestamps of the log) uses
    the same clock.
    """
    _, timestamp_ns = parse_synced_filename(bin_path.name)
    if timestamp_ns is None:
        raise ValueError(f"Could not read the time from the TruckDrive file name: {bin_path.name}")
    return timestamp_ns


def _point_times_us(bin_path: Path, offsets_ns: np.ndarray) -> np.ndarray:
    """Per-point times in microseconds on the clock of the log: the file time plus the offset of every point."""
    return (_file_time_ns(bin_path) + np.round(offsets_ns).astype(np.int64)) // 1000


def _aeva_intensity(intensity_db: np.ndarray) -> np.ndarray:
    """Map the Aeva intensity in dB (column 4) to the uint8 INTENSITY without merging two values.

    The dB lie on a grid of :data:`AEVA_INTENSITY_DB_STEP`, so ``255 + dB / step`` is an integer. Values outside
    0..255 (above 0 dB or below about -78.6 dB, not seen in the data) are clipped.
    """
    return np.clip(np.round(255.0 + intensity_db / AEVA_INTENSITY_DB_STEP), 0, 255).astype(np.uint8)


def _load_aeva_joint_bin(
    bin_path: Path, lidar_id: LidarID, lidar_metadata: LidarMetadata
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Load an Aeva joint-lidar ``.bin`` (float64, 11 columns per point).

    The TruckDrive devkit lists the columns as x, y, z, intensity, velocity, reflectivity, time_offset_ns, sensor_id,
    vx, vy, vz. In the data, columns 3 and 4 are swapped: column 3 is the radial velocity in m/s (vx, vy, vz is column 3
    times the unit vector from the sensor to the point) and column 4 the intensity in dB (-75 to -15). They are kept
    as follows:

    - columns 0 to 2: x, y, z,
    - column 3: :attr:`~LidarFeature.RADIAL_VELOCITY`,
    - column 4: :attr:`~LidarFeature.INTENSITY`, mapped without loss to uint8 (see :func:`_aeva_intensity`),
    - column 5: :attr:`~LidarFeature.REFLECTIVITY`,
    - column 6: :attr:`~LidarFeature.TIMESTAMPS`, as the file time plus the offset, in microseconds,
    - column 7: :attr:`~LidarFeature.SENSOR` (1 to 7).

    Columns 8 to 10 (the velocity vector) are dropped: they follow from the radial velocity, the point and the pose of
    its sensor (:attr:`LidarMetadata.sensors_to_imu_se3`).
    """
    raw = np.fromfile(bin_path, dtype=np.float64)
    if raw.size == 0:
        point_count = 0
        points = raw.reshape((0, 11))
    else:
        if raw.size % 11 != 0:
            raise ValueError(f"{bin_path} is not divisible by 11 Aeva columns")
        points = raw.reshape((-1, 11))
        point_count = points.shape[0]

    point_cloud_3d = points[:, :3].astype(np.float32, copy=False)

    # convert lidar to ego frame
    lidar_extrinsic = lidar_metadata.lidar_to_imu_se3
    point_cloud_3d = reframe_points_3d_array(
        from_origin=lidar_extrinsic,
        to_origin=PoseSE3.identity(),
        points_3d_array=point_cloud_3d,  # type: ignore
    )

    ids = np.full(point_count, int(lidar_id), dtype=np.uint8)
    features: Dict[str, np.ndarray] = {
        LidarFeature.IDS.serialize(): ids,
    }
    if point_count > 0:
        features[LidarFeature.INTENSITY.serialize()] = _aeva_intensity(points[:, 4])
        features[LidarFeature.TIMESTAMPS.serialize()] = _point_times_us(bin_path, points[:, 6])
        # Column 7 of the joint cloud numbers the Aeva sensor of every point (1 to 7).
        features[LidarFeature.SENSOR.serialize()] = points[:, 7].astype(np.uint8)
        features[LidarFeature.RADIAL_VELOCITY.serialize()] = points[:, 3].astype(np.float32)
        features[LidarFeature.REFLECTIVITY.serialize()] = points[:, 5].astype(np.float32)
    return point_cloud_3d, features


def _load_ouster_bin(
    bin_path: Path, lidar_id: LidarID, lidar_metadata: LidarMetadata
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Load an Ouster ``.bin`` (float32, 7 columns per point).

    The columns are x, y, z, intensity, rel_time_ns, reflectivity and ring (TruckDrive devkit). The intensity of the
    files is Ouster's signal (photon counts, up to several thousand), which does not fit the uint8
    :attr:`~LidarFeature.INTENSITY`. The reflectivity (column 5, Ouster's calibrated reflectivity, 1 to 255) does, and
    is kept as INTENSITY. The signal is dropped. The time is kept as the file time plus the offset, in microseconds, and
    the ring as :attr:`~LidarFeature.CHANNEL`.
    """
    raw = np.fromfile(bin_path, dtype=np.float32)
    if raw.size == 0:
        point_count = 0
        points = raw.reshape((0, 7))
    else:
        if raw.size % 7 != 0:
            raise ValueError(f"{bin_path} is not divisible by 7 Ouster columns")
        points = raw.reshape((-1, 7))
        point_count = points.shape[0]

    point_cloud_3d = points[:, :3].astype(np.float32, copy=False)

    # convert lidar to ego frame
    lidar_extrinsic = lidar_metadata.lidar_to_imu_se3
    point_cloud_3d = reframe_points_3d_array(
        from_origin=lidar_extrinsic,
        to_origin=PoseSE3.identity(),
        points_3d_array=point_cloud_3d,  # type: ignore
    )

    ids = np.full(point_count, int(lidar_id), dtype=np.uint8)
    features: Dict[str, np.ndarray] = {
        LidarFeature.IDS.serialize(): ids,
    }
    if point_count > 0:
        features[LidarFeature.INTENSITY.serialize()] = np.clip(np.round(points[:, 5]), 0, 255).astype(np.uint8)
        features[LidarFeature.TIMESTAMPS.serialize()] = _point_times_us(bin_path, points[:, 4])
        features[LidarFeature.CHANNEL.serialize()] = points[:, 6].astype(np.uint8)
    return point_cloud_3d, features


def _resolve_ouster_lidar_id(bin_path: Path) -> LidarID:
    path_str = bin_path.as_posix()
    if "forward_center" in path_str:
        return LidarID.LIDAR_FRONT
    if "sideward_left" in path_str:
        return LidarID.LIDAR_SIDE_LEFT
    if "sideward_right" in path_str:
        return LidarID.LIDAR_SIDE_RIGHT
    raise ValueError(f"Could not resolve Ouster lidar id from path: {bin_path}")


def load_truckdrive_point_cloud_data_from_path(
    bin_path: Union[Path, str],
    lidar_metadatas: Optional[Dict[LidarID, LidarMetadata]] = None,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Load a TruckDrive lidar ``.bin`` into py123d point cloud layout.

      Points are stored in the frame of their sensor (for the Aeva stream, the frame of the forward center Aeva)
    and are moved to the ego frame with the extrinsic of the lidar.

      :param bin_path: Absolute path to the ``.bin`` file.
      :param lidar_metadatas: Per-lidar metadata of the stored modality, keyed by ``LidarID``.
      :return: ``(point_cloud_3d, point_cloud_features)`` with xyz float32 and feature arrays.
    """
    bin_path = Path(bin_path)
    path_str = bin_path.as_posix()

    if _AEVA_JOINT_PATH_MARKER in path_str:
        return _load_aeva_joint_bin(bin_path, AEVA_LIDAR_ID, lidar_metadatas[AEVA_LIDAR_ID])

    if _OUSTER_PATH_MARKER in path_str:
        return _load_ouster_bin(
            bin_path, _resolve_ouster_lidar_id(bin_path), lidar_metadatas[_resolve_ouster_lidar_id(bin_path)]
        )

    raise ValueError(f"Unrecognized TruckDrive lidar path: {bin_path}")
