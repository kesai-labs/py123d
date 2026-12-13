"""KITScenes Multimodal on-disk point cloud loaders for py123d path-based lidar and radar I/O."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np
import numpy.typing as npt
import pyarrow.parquet as pq

from py123d.datatypes import LidarFeature
from py123d.datatypes.sensors.radar import RADAR_FEATURE_DTYPES, RadarFeature
from py123d.geometry import PoseSE3
from py123d.geometry.transform import reframe_points_3d_array
from py123d.parser.kitscenes.kitscenes_constants import (
    CALIBRATION_FILE,
    KITSCENES_VLS128_COLUMNS,
    LIDAR_ID_MAPPING,
    RADAR_ID_MAPPING,
)

# Lidar coordinates are stored as int32 in units of the ``discretization_resolution`` file metadata (5 mm).
_DEFAULT_DISCRETIZATION_RESOLUTION = 0.005
_LIDAR_COLUMNS = ["x", "y", "z", "reflectivity", "timestamp", "ring"]
_OPTIONAL_LIDAR_COLUMNS = ["sensor_specific_data"]
_RADAR_COLUMNS = ["x", "y", "z", "rcs", "range_rate", "azimuth_std", "elevation_std", "timestamp", "detection_id"]


@lru_cache(maxsize=64)
def _load_sensor_to_imu_se3(calibration_path: Path, sensor_name: str) -> PoseSE3:
    with calibration_path.open("r", encoding="utf-8") as file:
        calibration = json.load(file)
    return PoseSE3.from_transformation_matrix(np.array(calibration[sensor_name]["T_to_reference"], dtype=np.float64))


def load_kitscenes_lidar_timestamps_us(parquet_path: Union[Path, str]) -> npt.NDArray[np.int64]:
    """Load the per-point timestamps of all valid points of a lidar sweep, in microseconds."""
    table = pq.read_table(parquet_path, columns=["x", "y", "z", "timestamp"])
    valid = _valid_point_mask(table)
    return _seconds_to_us(table.column("timestamp").to_numpy()[valid])


def load_kitscenes_point_cloud_data_from_path(
    parquet_path: Union[Path, str],
) -> Tuple[npt.NDArray[np.float32], Dict[str, np.ndarray]]:
    """Load a KITScenes lidar sweep into the py123d point cloud layout.

    Points are stored in the sensor frame without ego-motion compensation. They are transformed to the ego frame
    using the extrinsic from the scene's ``calib.json``. Invalid returns, stored as points at the origin, are removed.
    The ring is kept as :attr:`~LidarFeature.CHANNEL`. For the organized clouds of the spinning lidars (roof and
    corner), the column of every point is kept as :attr:`~LidarFeature.COLUMN` (the firing; see
    :func:`_organized_cloud_columns`), and for the Hesai lidars the return (bit 8 of ``sensor_specific_data``) as
    :attr:`~LidarFeature.RETURN_INDEX`. The Seyond lidars (front, rear, left, right) store unorganized clouds with ring
    0 only.

    :param parquet_path: Absolute path to ``<scene>/<lidar_name>/<frame_index>.parquet``.
    :return: ``(point_cloud_3d, point_cloud_features)`` with xyz float32 in the ego frame and feature arrays.
    """
    parquet_path = Path(parquet_path)
    lidar_name = parquet_path.parent.name
    lidar_id = LIDAR_ID_MAPPING[lidar_name]
    lidar_to_imu_se3 = _load_sensor_to_imu_se3(parquet_path.parent.parent / CALIBRATION_FILE, lidar_name)

    schema = pq.read_schema(parquet_path)
    columns = _LIDAR_COLUMNS + [name for name in _OPTIONAL_LIDAR_COLUMNS if name in schema.names]
    table = pq.read_table(parquet_path, columns=columns)
    file_metadata = table.schema.metadata or {}
    resolution = float(file_metadata.get(b"discretization_resolution", _DEFAULT_DISCRETIZATION_RESOLUTION))

    valid = _valid_point_mask(table)
    xyz = np.stack([table.column(axis).to_numpy()[valid] for axis in ("x", "y", "z")], axis=-1)
    point_cloud_3d = reframe_points_3d_array(
        from_origin=lidar_to_imu_se3,
        to_origin=PoseSE3.identity(),
        points_3d_array=xyz.astype(np.float64) * resolution,
    ).astype(np.float32)

    # Reflectivity is ~[0, 1] for diffuse surfaces and exceeds 1 for retroreflectors (e.g. signs, plates).
    reflectivity = table.column("reflectivity").to_numpy()[valid]
    point_cloud_features = {
        LidarFeature.IDS.serialize(): np.full(len(point_cloud_3d), int(lidar_id), dtype=np.uint8),
        LidarFeature.INTENSITY.serialize(): (np.clip(reflectivity, 0.0, 1.0) * 255.0).astype(np.uint8),
        LidarFeature.CHANNEL.serialize(): table.column("ring").to_numpy()[valid].astype(np.uint8),
        LidarFeature.TIMESTAMPS.serialize(): _seconds_to_us(table.column("timestamp").to_numpy()[valid]),
    }

    # The column (firing) of every point of an organized cloud, and the second returns of the Hesai lidars.
    ring = table.column("ring").to_numpy()
    sensor_specific_data = (
        table.column("sensor_specific_data").to_numpy() if "sensor_specific_data" in table.column_names else None
    )
    height = int(file_metadata.get(b"pcl_height", b"1"))
    width = int(file_metadata.get(b"pcl_width", str(len(ring)).encode()))
    column, return_index = _organized_cloud_columns(ring, height, width, sensor_specific_data, valid)
    if column is not None:
        point_cloud_features[LidarFeature.COLUMN.serialize()] = column[valid]
    if return_index is not None and _is_hesai(lidar_name, width):
        point_cloud_features[LidarFeature.RETURN_INDEX.serialize()] = return_index[valid]
    return point_cloud_3d, point_cloud_features


def _is_hesai(lidar_name: str, width: int) -> bool:
    """Whether a lidar is a Hesai (corner lidars, and the OT128 roof lidar of 2026), whose ``sensor_specific_data``
    flags the second returns in bit 8 (KITScenes devkit, docs/sensors.md). The Velodyne roof lidar of 2025 has
    :data:`KITSCENES_VLS128_COLUMNS` columns, the Seyond lidars have no organized cloud."""
    if lidar_name.startswith("lidar_corner"):
        return True
    return lidar_name == "lidar_top" and width != KITSCENES_VLS128_COLUMNS


def _organized_cloud_columns(
    ring: npt.NDArray[np.uint8],
    height: int,
    width: int,
    sensor_specific_data: Optional[npt.NDArray[np.uint16]],
    valid: Optional[npt.NDArray[np.bool_]] = None,
) -> Tuple[Optional[npt.NDArray[np.uint16]], Optional[npt.NDArray[np.uint8]]]:
    """The column (firing) and the return of every point of an organized cloud of ``height`` rings by ``width``.

    The files store the organized cloud of a spinning lidar either ring by ring (the roof lidars: ``ring == i //
    width``) or firing by firing (the corner lidars: ``ring == i % height``), with the invalid returns in place. A
    Hesai lidar stores two returns: the files then alternate a column of first returns and one of second returns of the
    same firing, the second ones with bit 8 of ``sensor_specific_data`` set. The column of a point is then its firing.

    :return: ``(column, return_index)`` for every point of the file (before removing the invalid returns), each
        ``None`` if the cloud is not organized or the layout is not one of the above.
    """
    count = len(ring)
    if height <= 1 or count != height * width:
        return None, None
    index = np.arange(count)
    if np.array_equal(ring, index // width):
        column = index % width
    elif np.array_equal(ring, index % height):
        column = index // height
    else:
        return None, None
    return_index = None
    if sensor_specific_data is not None:
        return_index = ((sensor_specific_data.astype(np.int64) >> 8) & 1).astype(np.uint8)
        # Two returns per firing: odd columns hold the second returns.
        checked = slice(None) if valid is None else valid
        if width % 2 == 0 and np.array_equal(return_index[checked], (column[checked] % 2).astype(np.uint8)):
            column = column // 2
    return column.astype(np.uint16), return_index


def load_kitscenes_radar_timestamp_us(parquet_path: Union[Path, str]) -> Optional[int]:
    """Load the timestamp of a radar sweep in microseconds. All detections of a sweep share one timestamp."""
    timestamps_s = pq.read_table(parquet_path, columns=["timestamp"]).column("timestamp").to_numpy()
    if len(timestamps_s) == 0:
        return None
    return int(_seconds_to_us(np.median(timestamps_s)))


def load_kitscenes_radar_point_cloud_data_from_path(
    parquet_path: Union[Path, str],
) -> Tuple[npt.NDArray[np.float32], Dict[str, np.ndarray]]:
    """Load a KITScenes radar sweep (Continental ARS548 detections) into the py123d point cloud layout.

    Detections are stored in the sensor frame and transformed to the ego frame with the extrinsic from the scene's
    ``calib.json``. The raw radial velocity (``range_rate``) is kept and additionally projected onto the ego-frame
    ray direction, as in the other radar parsers. It is not ego-motion compensated.

    :param parquet_path: Absolute path to ``<scene>/<radar_name>/<frame_index>.parquet``.
    :return: ``(point_cloud_3d, point_cloud_features)`` with xyz float32 in the ego frame and feature arrays.
    """
    parquet_path = Path(parquet_path)
    radar_name = parquet_path.parent.name
    radar_id = RADAR_ID_MAPPING[radar_name]
    radar_to_imu_se3 = _load_sensor_to_imu_se3(parquet_path.parent.parent / CALIBRATION_FILE, radar_name)

    table = pq.read_table(parquet_path, columns=_RADAR_COLUMNS)
    xyz_sensor = np.stack([table.column(axis).to_numpy() for axis in ("x", "y", "z")], axis=-1).astype(np.float64)
    point_cloud_3d = reframe_points_3d_array(
        from_origin=radar_to_imu_se3,
        to_origin=PoseSE3.identity(),
        points_3d_array=xyz_sensor,
    ).astype(np.float32)

    radial_velocity = table.column("range_rate").to_numpy()
    direction_ego = xyz_sensor @ radar_to_imu_se3.rotation_matrix.T
    direction_norm = np.linalg.norm(direction_ego, axis=-1, keepdims=True)
    unit_direction_ego = np.divide(
        direction_ego, direction_norm, out=np.zeros_like(direction_ego), where=direction_norm > 0
    )
    velocity_ego = unit_direction_ego * radial_velocity[:, None]

    features = {
        RadarFeature.IDS: np.full(len(point_cloud_3d), int(radar_id)),
        RadarFeature.TIMESTAMPS: _seconds_to_us(table.column("timestamp").to_numpy()),
        RadarFeature.CLUSTER_ID: table.column("detection_id").to_numpy(),
        RadarFeature.RCS: table.column("rcs").to_numpy(),
        RadarFeature.RADIAL_VELOCITY: radial_velocity,
        RadarFeature.VELOCITY_X: velocity_ego[:, 0],
        RadarFeature.VELOCITY_Y: velocity_ego[:, 1],
        RadarFeature.AZIMUTH_STD: table.column("azimuth_std").to_numpy(),
        RadarFeature.ELEVATION_STD: table.column("elevation_std").to_numpy(),
    }
    point_cloud_features = {
        feature.serialize(): values.astype(RADAR_FEATURE_DTYPES[feature]) for feature, values in features.items()
    }
    return point_cloud_3d, point_cloud_features


def _valid_point_mask(table) -> npt.NDArray[np.bool_]:
    """Invalid returns are stored as points exactly at the sensor origin."""
    return (
        (table.column("x").to_numpy() != 0) | (table.column("y").to_numpy() != 0) | (table.column("z").to_numpy() != 0)
    )


def _seconds_to_us(timestamps_s: npt.NDArray[np.float64]) -> npt.NDArray[np.int64]:
    return np.round(timestamps_s * 1e6).astype(np.int64)
