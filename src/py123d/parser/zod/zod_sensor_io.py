"""Lidar and radar loaders of the Zenseact Open Dataset (ZOD) for path-based I/O."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import numpy.typing as npt

from py123d.datatypes import LidarFeature
from py123d.datatypes.sensors.radar import RadarFeature, RadarID, RadarMetadata
from py123d.geometry.transform import rel_to_abs_points_3d_array
from py123d.parser.zod.utils.zod_constants import ZOD_EGO_RETURNS_BOX, ZOD_RADAR_ID
from py123d.parser.zod.utils.zod_utils import (
    ZodEgoMotion,
    motion_compensate_points,
    motion_compensate_scan,
    read_json,
    zod_diode_to_lidar_ids_and_channels,
    zod_lidar_to_ego_matrix,
    zod_scan_time_us,
)


@lru_cache(maxsize=16)
def _load_ego_motion(path: Path) -> ZodEgoMotion:
    return ZodEgoMotion.from_json(path)


@lru_cache(maxsize=16)
def _load_lidar_to_ego(path: Path) -> npt.NDArray[np.float64]:
    return zod_lidar_to_ego_matrix(read_json(path))


def load_zod_point_cloud_data_from_path(
    npy_path: Union[Path, str],
    sensor_root: Union[Path, str],
    load_kwargs: Optional[Dict[str, Any]],
) -> Tuple[npt.NDArray[np.float32], Dict[str, np.ndarray]]:
    """Loads one ZOD lidar scan, motion compensated into the reference frame at one time.

    The scan holds the points of the VLS-128 and the two VLP-16 in the VLS-128 frame, each measured at its own time.
    ZOD compensates the scans of Sequences and Drives to the file-name time (``is_compensated`` true in the info), not
    those of Frames (false). A compensated scan is moved rigidly with the ego poses of ``ego_motion.json`` (see
    :func:`~py123d.parser.zod.utils.zod_utils.motion_compensate_scan`), every point of another with the ego pose at
    its own time (:func:`~py123d.parser.zod.utils.zod_utils.motion_compensate_points`), into the reference frame (the
    123D IMU frame, ISO 8855 at the rear axle) at ``target_timestamp_us``.

    The points that hit the ego vehicle are removed as the devkit's ``LidarData.from_npy`` does by default.

    :param npy_path: Absolute path to ``<entry folder>/lidar_velodyne/<id>_<vehicle>_<time>.npy``.
    :param sensor_root: The ZOD data root, against which the paths in ``load_kwargs`` are resolved.
    :param load_kwargs: ``target_timestamp_us`` (time of the compensated sweep, epoch microseconds),
        ``is_compensated`` (the flag of the scan in the info), ``ego_motion_path`` and ``calibration_path`` (relative
        to ``sensor_root``).
    :return: (N, 3) float32 points in the reference frame and the features ``ids`` (lidar id per point),
        ``channel`` (diode index within its lidar), ``intensity`` and ``timestamps`` (epoch microseconds).
    """
    assert load_kwargs is not None, "ZOD lidar loading needs the load kwargs written by the ZOD parser."
    assert "is_compensated" in load_kwargs, (
        "The ZOD load kwargs lack is_compensated: logs that store ZOD lidar as file paths must be converted again."
    )
    npy_path = Path(npy_path)
    sensor_root = Path(sensor_root)
    scan = np.load(npy_path)

    xyz_lidar = np.stack([scan["x"], scan["y"], scan["z"]], axis=-1)
    scan = scan[~np.all((xyz_lidar > ZOD_EGO_RETURNS_BOX[0]) & (xyz_lidar < ZOD_EGO_RETURNS_BOX[1]), axis=-1)]

    scan_timestamp_us = zod_scan_time_us(npy_path)
    point_timestamps_us = scan_timestamp_us + scan["timestamp"].astype(np.int64)
    points_lidar = np.stack([scan["x"], scan["y"], scan["z"]], axis=-1)
    lidar_to_ego = _load_lidar_to_ego(sensor_root / load_kwargs["calibration_path"])
    ego_motion = _load_ego_motion(sensor_root / load_kwargs["ego_motion_path"])
    target_timestamp_us = int(load_kwargs["target_timestamp_us"])
    if load_kwargs["is_compensated"]:
        points_ego = motion_compensate_scan(
            points_lidar, lidar_to_ego, ego_motion, scan_timestamp_us, target_timestamp_us
        )
    else:
        points_ego = motion_compensate_points(
            points_lidar, point_timestamps_us, lidar_to_ego, ego_motion, target_timestamp_us
        )

    lidar_ids, channels = zod_diode_to_lidar_ids_and_channels(scan["diode_index"])
    point_cloud_features = {
        LidarFeature.IDS.serialize(): lidar_ids,
        LidarFeature.CHANNEL.serialize(): channels,
        LidarFeature.INTENSITY.serialize(): scan["intensity"].astype(np.uint8),
        LidarFeature.TIMESTAMPS.serialize(): point_timestamps_us,
    }
    return points_ego.astype(np.float32), point_cloud_features


@lru_cache(maxsize=4)
def load_zod_radar_file(npy_path: Path) -> np.ndarray:
    """All detections of a ZOD radar file (one per sequence or drive), a structured array with the fields of the
    devkit's ``RadarData`` (``zod/data_classes/sensor.py``): ``scan_index``, ``timestamp`` (epoch nanoseconds, one per
    scan), ``radar_range``, ``azimuth_angle``, ``elevation_angle``, ``range_rate``, ``amplitude``, ``validity``,
    ``mode`` and ``quality``."""
    return np.load(npy_path)


def zod_radar_scan_times_us(npy_path: Union[Path, str]) -> Dict[int, int]:
    """The time of each scan of a radar file: scan index -> epoch microseconds."""
    detections = load_zod_radar_file(Path(npy_path))
    scan_indices, first = np.unique(detections["scan_index"], return_index=True)
    times_us = (detections["timestamp"][first].astype(np.int64) + 500) // 1000
    return {int(index): int(time_us) for index, time_us in zip(scan_indices, times_us)}


def load_zod_radar_point_cloud_data_from_path(
    npy_path: Union[Path, str],
    radar_metadatas: Dict[RadarID, RadarMetadata],
    load_kwargs: Optional[Dict[str, Any]],
) -> Tuple[npt.NDArray[np.float32], Dict[str, np.ndarray]]:
    """Loads one scan of a ZOD radar file in the reference frame.

    The detections are given in spherical coordinates of the radar frame and are converted as the devkit's
    ``RadarData.get_cartesian_coordinates`` (x = r cos(el) cos(az), y = r cos(el) sin(az), z = r sin(el)), then moved
    with the radar extrinsic into the reference frame. A scan is a snapshot at one time (not compensated).

    :param npy_path: Absolute path to the radar file of a sequence or drive.
    :param radar_metadatas: The metadata of the front radar (its extrinsic).
    :param load_kwargs: ``scan_index``, the scan to load.
    :return: (N, 3) float32 points and the features ``ids``, ``timestamps`` (epoch microseconds), ``radial_velocity``
        (``range_rate``, m/s, negative when approaching), ``snr`` (``amplitude``) and ``confidence`` (``quality``).
    """
    assert load_kwargs is not None, "ZOD radar loading needs the load kwargs written by the ZOD parser."
    detections = load_zod_radar_file(Path(npy_path))
    scan = detections[detections["scan_index"] == int(load_kwargs["scan_index"])]
    radar_range = scan["radar_range"].astype(np.float64)
    azimuth = scan["azimuth_angle"].astype(np.float64)
    elevation = scan["elevation_angle"].astype(np.float64)
    points_radar = np.stack(
        [
            radar_range * np.cos(elevation) * np.cos(azimuth),
            radar_range * np.cos(elevation) * np.sin(azimuth),
            radar_range * np.sin(elevation),
        ],
        axis=-1,
    )
    points_ego = rel_to_abs_points_3d_array(radar_metadatas[ZOD_RADAR_ID].radar_to_imu_se3, points_radar)
    features = {
        RadarFeature.IDS.serialize(): np.full(len(scan), int(ZOD_RADAR_ID), dtype=np.uint8),
        RadarFeature.TIMESTAMPS.serialize(): (scan["timestamp"].astype(np.int64) + 500) // 1000,
        RadarFeature.RADIAL_VELOCITY.serialize(): scan["range_rate"].astype(np.float32),
        RadarFeature.SNR.serialize(): scan["amplitude"].astype(np.float32),
        RadarFeature.CONFIDENCE.serialize(): scan["quality"].astype(np.float32),
    }
    return points_ego.astype(np.float32), features
