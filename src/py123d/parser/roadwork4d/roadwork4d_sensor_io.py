from pathlib import Path
from typing import Sequence

import numpy as np
import numpy.typing as npt

from py123d.common.utils.dependencies import check_dependencies


def load_depth_point_cloud(
    path: Path, frame_id: int, normalized_intrinsics: Sequence[float]
) -> tuple[npt.NDArray[np.float32], dict[str, np.ndarray]]:
    """Back-project valid metric camera Z into camera-centred ISO axes (forward, left, up)."""
    check_dependencies(["h5py", "hdf5plugin"], optional_name="roadwork4d")
    import h5py

    with h5py.File(path, "r") as depth_file:
        depth = depth_file["depths"][frame_id]
        continuity = depth_file["continuity"][frame_id].astype(bool)

    height, width = depth.shape
    fx, fy, cx, cy = np.asarray(normalized_intrinsics) * [width, height, width, height]
    row, col = np.nonzero(continuity & np.isfinite(depth) & (depth > 0))
    z = depth[row, col]
    return np.column_stack((z, (cx - col) * z / fx, (cy - row) * z / fy)).astype(np.float32), {}
