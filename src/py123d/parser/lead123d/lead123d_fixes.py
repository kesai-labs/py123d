"""Corrections of the lidar metadata of the ``lead123d`` logs (LEAD's CARLA logs, ``ln2697/l3ad`` on HuggingFace).

The logs are written by LEAD, not converted by py123d, and their lidar metadata disagrees with their points:

- The pose. LEAD moves the points from CARLA's vehicle frame into the rear axle (IMU) frame (by the center to IMU
  offset of the Lincoln MKZ, 1.64855 m forward and 0.38579 m down), but writes the mounting position of the CARLA
  lidar unchanged as ``lidar_to_imu_se3``: (0, 0, 2.5) instead of (1.64855, 0, 2.11421). A fit of the lidar position
  to the points of 6,590 sweeps of 841 logs gives (1.648, 0.001, 2.113).
- The name: ``"LidarID.LIDAR_TOP"`` (``str()`` of the enum) instead of ``"lidar_top"`` (``serialize()``, as the
  parsers of py123d name a lidar without a name of its own).
- The sensor model is missing. Each of LEAD's two CARLA lidars has 64 lasers from +10 to -30 degrees, evenly spaced
  (the settings of the CARLA leaderboard: 64 channels, upper_fov 10, lower_fov -30, 10 Hz at 20 simulator frames per
  second, so half a turn per frame).

The points of a sweep are not changed here. Note that a sweep of these logs holds two frames: the half turns of both
lidars of the current frame, then those of the frame before, moved by LEAD into the current ego frame. The points of
the frame before therefore come from where the lidar was 50 ms earlier (up to 1.1 m behind it at 22 m/s), and a sweep covers
every direction twice. The points carry no feature that tells the two frames apart.

Usage::

    from py123d.parser.lead123d.lead123d_fixes import fix_lidar_metadata_of_logs
    fix_lidar_metadata_of_logs(Path("$PY123D_DATA_ROOT/logs/carla_train"))
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Final, List, Optional

import numpy as np
import pyarrow as pa

from py123d.api.utils.arrow_metadata_utils import add_metadata_to_arrow_schema, get_metadata_from_arrow_schema
from py123d.datatypes.sensors.lidar import LidarMetadata, LidarModel, LidarScanPattern
from py123d.geometry import PoseSE3

logger = logging.getLogger(__name__)

# The lidar file of a lead123d log.
LEAD123D_LIDAR_FILE: Final[str] = "lidar.lidar_top.arrow"

# The center to IMU (rear axle) offset of LEAD's ego vehicle (py123d's CARLA Lincoln MKZ 2020 metadata).
_CENTER_TO_IMU_X: Final[float] = 1.64855
_CENTER_TO_IMU_Z: Final[float] = 0.38579

# The position of the lidar that LEAD writes (its CARLA mounting position) and the one of its points.
LEAD123D_WRITTEN_LIDAR_XYZ: Final[tuple] = (0.0, 0.0, 2.5)
LEAD123D_LIDAR_XYZ: Final[tuple] = (0.0 + _CENTER_TO_IMU_X, 0.0, 2.5 - _CENTER_TO_IMU_Z)

# Each of LEAD's two CARLA lidars. Laser i is CARLA's channel i, from the top laser down.
LEAD123D_LIDAR_MODEL: Final[LidarModel] = LidarModel(
    model_name="CARLA ray-cast lidar (64 channels, +10 to -30 degrees)",
    scan_pattern=LidarScanPattern.SPINNING,
    laser_elevations=np.deg2rad(np.linspace(10.0, -30.0, 64)),
)


def fixed_lidar_metadata(metadata: LidarMetadata) -> Optional[LidarMetadata]:
    """The corrected metadata of the lidar of a lead123d log, or None if it needs no correction.

    Only the position of the lidar that LEAD writes (0, 0, 2.5) is moved: metadata with another position (a log of a
    newer LEAD, or one corrected already) is returned as None. The rotation is kept.

    :param metadata: The lidar metadata of the log.
    :return: The corrected metadata, or None.
    """
    pose = metadata.lidar_to_imu_se3.array
    if not np.allclose(pose[:3], LEAD123D_WRITTEN_LIDAR_XYZ, atol=1e-6):
        return None
    fixed = pose.copy()
    fixed[:3] = LEAD123D_LIDAR_XYZ
    return LidarMetadata(
        lidar_name=metadata.lidar_id.serialize(),
        lidar_id=metadata.lidar_id,
        lidar_to_imu_se3=PoseSE3.from_array(fixed),
        segmentation_label_class=metadata.segmentation_label_class,
        has_arrival_time=metadata.has_arrival_time,
        lidar_model=metadata.lidar_model or LEAD123D_LIDAR_MODEL,
    )


def fix_lidar_metadata_of_log(log_dir: Path) -> bool:
    """Write the corrected lidar metadata into the lidar file of a lead123d log (the rows stay as they are).

    :param log_dir: The log directory.
    :return: Whether the file was changed.
    """
    path = Path(log_dir) / LEAD123D_LIDAR_FILE
    if not path.exists():
        return False
    with pa.memory_map(str(path)) as source:
        reader = pa.ipc.open_file(source)
        metadata = get_metadata_from_arrow_schema(reader.schema, LidarMetadata)
        fixed = fixed_lidar_metadata(metadata)
        if fixed is None:
            return False
        table = reader.read_all()
        schema = add_metadata_to_arrow_schema(table.schema, fixed)
        temporary = path.with_suffix(".arrow.tmp")
        with pa.OSFile(str(temporary), "wb") as sink:
            with pa.ipc.new_file(sink, schema) as writer:
                for batch in table.to_batches():
                    writer.write_batch(batch)
    os.replace(temporary, path)
    return True


def fix_lidar_metadata_of_logs(logs_root: Path) -> List[str]:
    """Correct the lidar metadata of every lead123d log below a folder (``<split>/<log>/`` or ``<log>/``).

    :param logs_root: The folder of the logs, e.g. ``$PY123D_DATA_ROOT/logs/carla_train``.
    :return: The names of the logs whose lidar file was changed.
    """
    changed = []
    for path in sorted(Path(logs_root).rglob(LEAD123D_LIDAR_FILE)):
        try:
            if fix_lidar_metadata_of_log(path.parent):
                changed.append(path.parent.name)
        except Exception as error:  # One broken log must not stop the others.
            logger.warning("lead123d: could not correct the lidar metadata of %s: %s", path.parent, error)
            path.with_suffix(".arrow.tmp").unlink(missing_ok=True)
    logger.info("lead123d: corrected the lidar metadata of %d logs in %s", len(changed), logs_root)
    return changed
