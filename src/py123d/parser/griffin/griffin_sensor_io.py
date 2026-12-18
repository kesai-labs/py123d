"""Lazy LiDAR loader for Griffin ``.ply`` point clouds.

Invoked from
:func:`py123d.common.io.lidar.path_lidar_io.load_point_cloud_data_from_path`
when a stored ``ParsedLidar`` is materialized (during conversion with the
``binary`` codec, or at read time with the ``path`` codec).

Griffin specifics handled here:

- Points are stored in the **lidar frame** (the lidar at the origin, X-forward,
  Y-left, Z-up): seen from the origin, the 80 rings span exactly -25 to +15 degrees
  (CARLA's lidar settings), and the ground lies 1.10 m below the origin, the height of
  the lidar in ``calib/lidar_top.json``. They are moved to the ego frame (on the ground,
  where the box labels and the ego pose are) with the extrinsic of the lidar.
- The intensity field is the **uppercase** ``I`` (a known gotcha: many tools
  expect lowercase ``intensity``). Candidate names are probed in priority order.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np

from py123d.common.utils.dependencies import check_dependencies
from py123d.datatypes import LidarFeature, LidarID, LidarMetadata
from py123d.geometry import PoseSE3
from py123d.geometry.transform import reframe_points_3d_array

# Candidate intensity property names, in priority order (Griffin uses ``I``).
_INTENSITY_FIELDS: Tuple[str, ...] = ("I", "intensity", "i")


def load_griffin_point_cloud_data_from_path(
    ply_path: Union[str, Path],
    lidar_metadatas: Optional[Dict[LidarID, LidarMetadata]] = None,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Load a Griffin LiDAR ``.ply`` into points in the ego frame and features.

    :param ply_path: Absolute path to the ``{frame}.ply`` LiDAR file.
    :param lidar_metadatas: Per-lidar metadata of the log, keyed by ``LidarID``. The points of the file are in the
        frame of the lidar and are moved to the ego frame with ``lidar_to_imu_se3`` of the top lidar.
    :return: Tuple of (point_cloud_3d ``[N, 3]`` float32 in the ego frame,
        features dict with intensity and per-point LiDAR ids).
    """
    check_dependencies(["plyfile"], "griffin")
    from plyfile import PlyData

    ply_path = Path(ply_path)
    assert ply_path.exists(), f"Griffin LiDAR file not found: {ply_path}"

    vertex = PlyData.read(str(ply_path))["vertex"]
    property_names = {prop.name for prop in vertex.properties}

    point_cloud_3d = np.stack(
        [
            np.asarray(vertex["x"], dtype=np.float32),
            np.asarray(vertex["y"], dtype=np.float32),
            np.asarray(vertex["z"], dtype=np.float32),
        ],
        axis=-1,
    )
    assert lidar_metadatas is not None, "Lidar metadatas must be provided for Griffin LiDAR loading."
    point_cloud_3d = reframe_points_3d_array(
        from_origin=lidar_metadatas[LidarID.LIDAR_TOP].lidar_to_imu_se3,
        to_origin=PoseSE3.identity(),
        points_3d_array=point_cloud_3d.astype(np.float64),
    ).astype(np.float32)
    num_points = len(point_cloud_3d)

    # The intensity of the files is a float in [0, 1] (4 decimals). It is stored as the uint8 of
    # :attr:`LidarFeature.INTENSITY`, scaled by 255 (a float there read back as uint8 would be all zeros).
    intensity_field = next((name for name in _INTENSITY_FIELDS if name in property_names), None)
    intensity = (
        np.round(np.clip(np.asarray(vertex[intensity_field], dtype=np.float64), 0.0, 1.0) * 255.0).astype(np.uint8)
        if intensity_field is not None
        else np.zeros(num_points, dtype=np.uint8)
    )

    lidar_ids = np.full(num_points, int(LidarID.LIDAR_TOP), dtype=np.uint8)

    point_cloud_features: Dict[str, np.ndarray] = {
        LidarFeature.INTENSITY.serialize(): intensity,
        LidarFeature.IDS.serialize(): lidar_ids,
    }
    return point_cloud_3d, point_cloud_features
