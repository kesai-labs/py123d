"""Lidar and radar loaders of the Zenseact Open Dataset (ZOD) for path-based I/O."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import numpy.typing as npt

from py123d.datatypes import LidarFeature
from py123d.datatypes.sensors.radar import RadarFeature
from py123d.parser.zod.utils.zod_constants import ZOD_EGO_RETURNS_BOX, ZOD_RADAR_ID
from py123d.parser.zod.utils.zod_utils import (
    ZodEgoMotion,
    epoch_to_us,
    motion_compensate_points,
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

    The scan holds the points of the VLS-128 and the two VLP-16 in the VLS-128 frame, each at its own time
    (``is_compensated: false``). Every point is moved with the ego poses of ``ego_motion.json`` into the reference
    frame (the 123D IMU frame, ISO 8855 at the rear axle) at ``target_timestamp_us`` (see
    :func:`~py123d.parser.zod.utils.zod_utils.motion_compensate_points`).

    :param npy_path: Absolute path to ``single_frames/<id>/lidar_velodyne/<id>_<vehicle>_<time>.npy``.
    :param sensor_root: The ZOD data root, against which the paths in ``load_kwargs`` are resolved.
    :param load_kwargs: ``target_timestamp_us`` (time of the compensated sweep, epoch microseconds),
        ``ego_motion_path`` and ``calibration_path`` (relative to ``sensor_root``) and ``remove_ego_returns``
        (drop the points inside the devkit's ego-returns box, as ``LidarData.from_npy`` does by default).
    :return: (N, 3) float32 points in the reference frame and the features ``ids`` (lidar id per point),
        ``channel`` (diode index within its lidar), ``intensity`` and ``timestamps`` (epoch microseconds).
    """
    assert load_kwargs is not None, "ZOD lidar loading needs the load kwargs written by the ZOD parser."
    npy_path = Path(npy_path)
    sensor_root = Path(sensor_root)
    scan = np.load(npy_path)

    if load_kwargs.get("remove_ego_returns", True):
        xyz_lidar = np.stack([scan["x"], scan["y"], scan["z"]], axis=-1)
        is_ego_return = np.all((xyz_lidar > ZOD_EGO_RETURNS_BOX[0]) & (xyz_lidar < ZOD_EGO_RETURNS_BOX[1]), axis=-1)
        scan = scan[~is_ego_return]

    point_timestamps_us = zod_scan_time_us(npy_path) + scan["timestamp"].astype(np.int64)
    points_ego = motion_compensate_points(
        points_lidar=np.stack([scan["x"], scan["y"], scan["z"]], axis=-1),
        point_timestamps_us=point_timestamps_us,
        lidar_to_ego=_load_lidar_to_ego(sensor_root / load_kwargs["calibration_path"]),
        ego_motion=_load_ego_motion(sensor_root / load_kwargs["ego_motion_path"]),
        target_timestamp_us=int(load_kwargs["target_timestamp_us"]),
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
def load_zod_radar_scans(npy_path: Path) -> np.ndarray:
    """All detections of a ZOD radar file (one file per sequence), a structured array with the fields of the devkit's
    ``RadarData`` (``zod/data_classes/sensor.py``): ``scan_index``, ``timestamp``, ``radar_range``, ``azimuth_angle``,
    ``elevation_angle``, ``range_rate``, ``amplitude``, ``validity``, ``mode`` and ``quality``."""
    return np.load(npy_path)


def zod_radar_scan_times_us(npy_path: Union[Path, str]) -> Dict[int, int]:
    """The time of each radar scan (scan index -> epoch microseconds)."""
    scans = load_zod_radar_scans(Path(npy_path))
    scan_indices, first = np.unique(scans["scan_index"], return_index=True)
    times_us = epoch_to_us(scans["timestamp"][first])
    return {int(index): int(time_us) for index, time_us in zip(scan_indices, times_us)}


def load_zod_radar_point_cloud_data_from_path(
    npy_path: Union[Path, str],
    sensor_root: Union[Path, str],
    load_kwargs: Optional[Dict[str, Any]],
) -> Tuple[npt.NDArray[np.float32], Dict[str, np.ndarray]]:
    """Loads one scan of a ZOD radar file in the reference frame.

    The detections are given in spherical coordinates of the radar frame and are converted as the devkit's
    ``RadarData.get_cartesian_coordinates`` (x = r cos(el) cos(az), y = r cos(el) sin(az), z = r sin(el)), then moved
    with ``FC.radar_extrinsics`` into the reference frame. A radar scan is an instantaneous snapshot (not compensated).

    :param npy_path: Absolute path to the radar file of a sequence.
    :param sensor_root: The ZOD data root, against which ``calibration_path`` is resolved.
    :param load_kwargs: ``scan_index`` (the scan to load) and ``calibration_path``.
    :return: (N, 3) float32 points and the features ``ids``, ``timestamps`` (epoch microseconds),
        ``radial_velocity`` (``range_rate``, m/s), ``received_signal_strength`` (``amplitude``), ``confidence``
        (``quality``) and ``is_quality_valid`` (``validity``).
    """
    assert load_kwargs is not None, "ZOD radar loading needs the load kwargs written by the ZOD parser."
    scans = load_zod_radar_scans(Path(npy_path))
    scan = scans[scans["scan_index"] == int(load_kwargs["scan_index"])]
    calibration = read_json(Path(sensor_root) / load_kwargs["calibration_path"])
    radar_to_ego = np.asarray(calibration["FC"]["radar_extrinsics"], dtype=np.float64)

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
    points_ego = points_radar @ radar_to_ego[:3, :3].T + radar_to_ego[:3, 3]
    features = {
        RadarFeature.IDS.serialize(): np.full(len(scan), int(ZOD_RADAR_ID), dtype=np.uint8),
        RadarFeature.TIMESTAMPS.serialize(): epoch_to_us(scan["timestamp"]),
        RadarFeature.RADIAL_VELOCITY.serialize(): scan["range_rate"].astype(np.float32),
        RadarFeature.RECEIVED_SIGNAL_STRENGTH.serialize(): scan["amplitude"].astype(np.float32),
        RadarFeature.CONFIDENCE.serialize(): scan["quality"].astype(np.float32),
        RadarFeature.IS_QUALITY_VALID.serialize(): scan["validity"].astype(np.uint8),
    }
    return points_ego.astype(np.float32), features
