"""LiDAR sweeps of an Arrow log as their users need them: the points motion-compensated to the sweep's end in the IMU
(rig) frame, with each point's LiDAR, and the sweep that each box row belongs to.

How a log stores a sweep differs by dataset. Some store all points of a sweep at the pose of the ego state on its sync
row (AV2, nuScenes, PandaSet, WOD, KITTI-360, ZOD), nuPlan at the pose at the sweep's start, others each point at its
own capture time (PAI-AV in both releases). :class:`~py123d.datatypes.sensors.lidar.LidarMetadata` states it
(``points_posed_at``), with the sensor's nominal sweep period and whether its extrinsic is known. Logs written before
these fields state none of them; for those the facts are taken from the dataset's name (the ``*_BY_DATASET`` tables
below).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np
import numpy.typing as npt
import pyarrow as pa
from scipy.spatial.transform import Rotation, Slerp

from py123d.api.scene.arrow.arrow_scene_api import ArrowSceneAPI
from py123d.api.scene.arrow.modalities.arrow_lidar import ArrowLidarReader
from py123d.api.scene.arrow.modalities.sync_utils import get_modality_table, get_sync_table
from py123d.datatypes import ModalityType, get_modality_key
from py123d.datatypes.sensors.lidar import LidarID, LidarMergedMetadata, LidarMetadata, LidarPointsPosedAt
from py123d.datatypes.vehicle_state.ego_state_metadata import EgoStateSE3Metadata
from py123d.parser.nuplan.utils.nuplan_constants import NUPLAN_EGO_STATE_SE3_METADATA
from py123d.parser.zod.utils.zod_constants import ZOD_LIDAR_SWEEP_PERIOD_US

#: ``LidarMetadata.points_posed_at`` of the logs written before it, by dataset. Checked on converted logs of each
#: (8 Dec 2026): the ego state on a sweep's sync row lies at the time whose pose the points are in (0.0 ms off on AV2,
#: nuScenes, WOD and KITTI-360, 0.2 ms on PandaSet); PAI-AV's points carry their own times. On nuPlan the ego state on
#: a sweep's sync row (the ego pose its lidar_pc row names) lies up to 5.5 ms from the sweep's start, and the points
#: follow the pose at the start: registering consecutive sweeps placed with the poses at their starts leaves no
#: residual that follows the ego states' offsets (slope 0.001 +- 0.008, 0: start, 1: ego state; 193 pairs, 9 logs).
POINTS_POSED_AT_BY_DATASET: Dict[str, LidarPointsPosedAt] = {
    "av2-sensor": LidarPointsPosedAt.SYNC_EGO_STATE,
    "kitti360": LidarPointsPosedAt.SYNC_EGO_STATE,
    "nuplan": LidarPointsPosedAt.SWEEP_START,
    "nuscenes": LidarPointsPosedAt.SYNC_EGO_STATE,
    "pandaset": LidarPointsPosedAt.SYNC_EGO_STATE,
    "wod-perception": LidarPointsPosedAt.SYNC_EGO_STATE,
    "zod": LidarPointsPosedAt.SYNC_EGO_STATE,
    "ncore": LidarPointsPosedAt.POINT_TIME,
    "physical-ai-av": LidarPointsPosedAt.POINT_TIME,
}
#: ``LidarMetadata.sweep_period_us`` of the logs written before it, by dataset
SWEEP_PERIOD_US_BY_DATASET: Dict[str, int] = {"zod": ZOD_LIDAR_SWEEP_PERIOD_US}
#: datasets whose LiDAR extrinsics are stand-ins (``LidarMetadata.extrinsic_is_known`` False) in logs written before it
EXTRINSIC_UNKNOWN_DATASETS = ("nuplan",)
#: the vehicle's centre height in the IMU frame where logs written before a correction hold another
EGO_CENTER_Z_BY_DATASET: Dict[str, float] = {"nuplan": NUPLAN_EGO_STATE_SE3_METADATA.center_to_imu_se3.z}
#: times this far outside a pose track take the pose at its nearest end; further out is an error. ZOD's sweeps reach
#: up to about 90 ms past the log's first and last ego state.
MAX_POSE_CLAMP_US = 200_000


@dataclass(frozen=True)
class LidarSweep:
    """One LiDAR sweep, motion-compensated to its end."""

    xyz: npt.NDArray[np.float64]
    """``[n, 3]`` the points in the IMU frame at ``end_us``."""

    intensity: Optional[npt.NDArray[np.uint8]]
    """``[n]`` intensity, if the log stores it."""

    lidar_ids: npt.NDArray[np.uint8]
    """``[n]`` the :class:`~py123d.datatypes.sensors.lidar.LidarID` of the LiDAR that measured each point."""

    timestamps_us: Optional[npt.NDArray[np.int64]]
    """``[n]`` capture time of each point, if the log stores it."""

    start_us: int
    end_us: int

    imu_to_global_at_end: npt.NDArray[np.float64]
    """``[4, 4]`` the IMU-to-global pose at ``end_us`` (of the poses the sweep was read with), which places
    ``xyz`` in the world."""


def read_lidar_sweep(
    log_dir: Union[Path, str],
    index: int,
    lidar_id: Union[LidarID, str] = LidarID.LIDAR_MERGED,
    imu_se3: Optional[Tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]]] = None,
    ego_box: Optional[npt.NDArray[np.float64]] = None,
) -> LidarSweep:
    """The sweep in row ``index`` of a LiDAR's table, motion-compensated to its end.

    Each point is placed in the world with the pose it is stored in (``points_posed_at``: the pose of the ego state on
    the sweep's sync row, at the sweep's start, or at its own capture time) and brought back into the IMU frame at the
    sweep's end. Times up to ``MAX_POSE_CLAMP_US`` outside the pose track take the pose at its nearest end.

    :param log_dir: The log directory.
    :param index: The row of the sweep in the LiDAR's table.
    :param lidar_id: The LiDAR table (default: the merged one).
    :param imu_se3: The poses to place the points with: times (µs) ``[m]`` and IMU-to-global poses ``[m, 7]`` as
        :class:`~py123d.geometry.PoseSE3Index`. Default: the log's ego states.
    :param ego_box: ``[2, 3]`` low and high corner of a box in the IMU frame (see :func:`ego_box`); the points stored
        inside it are dropped.
    :raises ValueError: If the log does not say how the sweep is stored and its dataset is not known, if the sweep
        holds points of a LiDAR its metadata lacks, if points stored at their own time have no time, or if a pose is
        needed far outside the pose track.
    """
    log_dir = Path(log_dir)
    scene = ArrowSceneAPI(log_dir)
    key = get_modality_key(ModalityType.LIDAR, lidar_id)
    metadata = scene.get_modality_metadata(ModalityType.LIDAR, lidar_id)
    assert isinstance(metadata, (LidarMetadata, LidarMergedMetadata)), f"{log_dir} has no LiDAR {lidar_id}"
    lidar = ArrowLidarReader.read_at_index(
        index=index, table=_table(log_dir, key), metadata=metadata, dataset=scene.dataset, log_dir=log_dir
    )
    assert lidar is not None, f"{log_dir}: no sweep in row {index} of {key}"
    start_us, end_us = lidar.timestamp_start.time_us, lidar.timestamp_end.time_us

    stored = np.asarray(lidar.xyz, np.float64)
    keep = slice(None) if ego_box is None else ~np.all((stored >= ego_box[0]) & (stored <= ego_box[1]), axis=1)
    stored = stored[keep]
    lidar_ids = _point_lidar_ids(lidar.ids, lidar.lidar_metadatas, len(lidar.xyz))[keep]
    timestamps_us = None if lidar.timestamps is None else np.asarray(lidar.timestamps, np.int64)[keep]
    intensity = None if lidar.intensity is None else np.asarray(lidar.intensity, np.uint8)[keep]

    posed_at = _points_posed_at(lidar.lidar_metadatas, scene.dataset)
    unknown = np.setdiff1d(lidar_ids, [int(i) for i in posed_at])
    if len(unknown) > 0:
        raise ValueError(f"{log_dir}: {key} holds points of LiDARs {unknown.tolist()} that its metadata lacks")
    pose_times_us = np.empty(len(stored), np.int64)
    for point_lidar_id, posed in posed_at.items():
        points = lidar_ids == int(point_lidar_id)
        if not points.any():
            continue
        if posed is LidarPointsPosedAt.SYNC_EGO_STATE:
            pose_times_us[points] = _sync_ego_state_time_us(log_dir, key, index)
        elif posed is LidarPointsPosedAt.SWEEP_START:
            pose_times_us[points] = start_us
        elif timestamps_us is None:
            raise ValueError(f"{log_dir}: the points of {key} are stored at their capture time, which the log lacks")
        else:
            pose_times_us[points] = timestamps_us[points]

    track = _PoseTrack(*(imu_se3 if imu_se3 is not None else _log_imu_se3(log_dir)))
    xyz, imu_to_global_at_end = _motion_compensate(stored, pose_times_us, track, end_us)
    return LidarSweep(xyz, intensity, lidar_ids, timestamps_us, start_us, end_us, imu_to_global_at_end)


def box_detection_sweeps(
    log_dir: Union[Path, str], lidar_id: Union[LidarID, str] = LidarID.LIDAR_MERGED
) -> npt.NDArray[np.int64]:
    """``[n]`` for every row of the log's box detections, the row of the sweep on its sync row in the LiDAR's table
    (-1: none). A box row shows the objects as that sweep scanned them."""
    log_dir = Path(log_dir)
    box_key = get_modality_key(ModalityType.BOX_DETECTIONS_SE3)
    lidar_key = get_modality_key(ModalityType.LIDAR, lidar_id)
    sweeps = np.full(_table(log_dir, box_key).num_rows, -1, np.int64)
    boxes, lidars = _sync_pairs(log_dir, box_key, lidar_key)
    sweeps[boxes] = lidars
    return sweeps


def ego_box(
    log_dir: Union[Path, str], margin_m: float = 0.0, ground_clearance_m: float = 0.0
) -> npt.NDArray[np.float64]:
    """``[2, 3]`` low and high corner of the ego vehicle's box in the IMU frame, from the log's
    :class:`~py123d.datatypes.vehicle_state.ego_state_metadata.EgoStateSE3Metadata`.

    :param margin_m: Added to the box along, across and above the vehicle.
    :param ground_clearance_m: The box starts this far above the bottom of the vehicle (the road).
    """
    scene = ArrowSceneAPI(Path(log_dir))
    metadata = scene.get_ego_state_se3_metadata()
    assert isinstance(metadata, EgoStateSE3Metadata), f"{log_dir} has no ego vehicle metadata"
    center = metadata.center_to_imu_se3
    assert np.allclose(center.rotation_matrix, np.eye(3)), "the vehicle's box must be aligned with the IMU frame"
    center_xyz = np.array([center.x, center.y, EGO_CENTER_Z_BY_DATASET.get(scene.dataset, center.z)])
    half = np.array([metadata.length, metadata.width, metadata.height]) / 2
    low, high = center_xyz - half - margin_m, center_xyz + half + margin_m
    low[2] = center_xyz[2] - half[2] + ground_clearance_m
    return np.stack([low, high])


def sweep_period_us(log_dir: Union[Path, str], lidar_id: Union[LidarID, str] = LidarID.LIDAR_MERGED) -> Optional[int]:
    """The nominal time from one sweep of the LiDAR to the next, if the log or its dataset states one."""
    scene = ArrowSceneAPI(Path(log_dir))
    periods = {m.sweep_period_us for m in _lidar_metadatas(scene, lidar_id).values()} - {None}
    assert len(periods) <= 1, f"{log_dir}: the LiDARs of {lidar_id} have different sweep periods {periods}"
    return periods.pop() if periods else SWEEP_PERIOD_US_BY_DATASET.get(scene.dataset)


def lidar_extrinsic_is_known(
    log_dir: Union[Path, str], lidar_id: Union[LidarID, str] = LidarID.LIDAR_MERGED
) -> Dict[LidarID, bool]:
    """For each LiDAR (of a merged table: each it holds), whether its ``lidar_to_imu_se3`` is the real extrinsic."""
    scene = ArrowSceneAPI(Path(log_dir))
    unknown_dataset = scene.dataset in EXTRINSIC_UNKNOWN_DATASETS
    return {i: m.extrinsic_is_known and not unknown_dataset for i, m in _lidar_metadatas(scene, lidar_id).items()}


def _table(log_dir: Path, modality_key: str) -> pa.Table:
    table = get_modality_table(log_dir, modality_key)
    assert table is not None, f"{log_dir} has no {modality_key}"
    return table


def _lidar_metadatas(scene: ArrowSceneAPI, lidar_id: Union[LidarID, str]) -> Dict[LidarID, LidarMetadata]:
    metadata = scene.get_modality_metadata(ModalityType.LIDAR, lidar_id)
    assert isinstance(metadata, (LidarMetadata, LidarMergedMetadata)), f"the log has no LiDAR {lidar_id}"
    return dict(metadata) if isinstance(metadata, LidarMergedMetadata) else {metadata.lidar_id: metadata}


def _points_posed_at(metadatas: Dict[LidarID, LidarMetadata], dataset: str) -> Dict[LidarID, LidarPointsPosedAt]:
    """Per LiDAR: the moment whose pose its points are stored in, from its metadata or else from the dataset."""
    facts = {}
    for lidar_id, metadata in metadatas.items():
        fact = metadata.points_posed_at
        if fact is None:
            if dataset not in POINTS_POSED_AT_BY_DATASET:
                raise ValueError(
                    f"The log of dataset {dataset!r} does not say how {lidar_id.name} stores its sweeps "
                    f"(LidarMetadata.points_posed_at), and the dataset is not among "
                    f"{sorted(POINTS_POSED_AT_BY_DATASET)}."
                )
            fact = POINTS_POSED_AT_BY_DATASET[dataset]
        facts[lidar_id] = fact
    return facts


def _point_lidar_ids(
    ids: Optional[npt.NDArray[np.uint8]], metadatas: Dict[LidarID, LidarMetadata], num_points: int
) -> npt.NDArray[np.uint8]:
    """The stored per-point ids; without them, the only LiDAR of the sweep's metadata."""
    if ids is not None:
        return np.asarray(ids, np.uint8)
    assert len(metadatas) == 1, f"a sweep of {len(metadatas)} LiDARs without per-point ids"
    return np.full(num_points, int(next(iter(metadatas))), np.uint8)


def _sync_pairs(log_dir: Path, from_key: str, to_key: str) -> Tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """The rows of ``from_key`` that share a sync row with a row of ``to_key``, and that row; one each."""
    sync = get_sync_table(log_dir)
    if from_key not in sync.column_names or to_key not in sync.column_names:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    pairs = sync.select([from_key, to_key]).drop_null()
    rows = np.unique(np.c_[pairs[from_key].to_numpy(), pairs[to_key].to_numpy()].astype(np.int64), axis=0)
    from_rows, count = np.unique(rows[:, 0], return_counts=True)
    if (count > 1).any():
        row = int(from_rows[count > 1][0])
        raise ValueError(f"{log_dir}: row {row} of {from_key} shares sync rows with several rows of {to_key}")
    return rows[:, 0], rows[:, 1]


def _sync_ego_state_time_us(log_dir: Path, lidar_key: str, index: int) -> int:
    """The time of the ego state on the sync row of the sweep in row ``index``."""
    ego_key = get_modality_key(ModalityType.EGO_STATE_SE3)
    lidar_rows, ego_rows = _sync_pairs(log_dir, lidar_key, ego_key)
    found = np.flatnonzero(lidar_rows == index)
    if len(found) == 0:
        raise ValueError(f"{log_dir}: the sweep in row {index} of {lidar_key} has no ego state on its sync row")
    return int(_table(log_dir, ego_key)[f"{ego_key}.timestamp_us"][int(ego_rows[found[0]])].as_py())


def _log_imu_se3(log_dir: Path) -> Tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]]:
    """All ego states of the log: times ``[m]`` and IMU-to-global poses ``[m, 7]``."""
    ego_key = get_modality_key(ModalityType.EGO_STATE_SE3)
    table = _table(log_dir, ego_key)
    poses = table[f"{ego_key}.imu_se3"].combine_chunks().values.to_numpy().reshape(-1, 7)
    return table[f"{ego_key}.timestamp_us"].to_numpy(), poses


class _PoseTrack:
    """IMU-to-global poses over time, interpolated linearly in position and spherically in rotation."""

    def __init__(self, timestamps_us: npt.NDArray[np.int64], imu_se3: npt.NDArray[np.float64]) -> None:
        imu_se3 = np.asarray(imu_se3, np.float64)
        self._timestamps_us = np.asarray(timestamps_us, np.int64)
        self._position = imu_se3[:, :3].copy()
        self._knots_s = (self._timestamps_us - self._timestamps_us[0]) / 1e6
        self._slerp = Slerp(self._knots_s, Rotation.from_quat(imu_se3[:, [4, 5, 6, 3]]))

    def at(self, times_us: npt.NDArray[np.int64]) -> Tuple[npt.NDArray[np.float64], Rotation]:
        """Positions ``[n, 3]`` and rotations at ``times_us``."""
        times_us = np.atleast_1d(np.asarray(times_us, np.int64))
        first, last = int(self._timestamps_us[0]), int(self._timestamps_us[-1])
        if times_us.min() < first - MAX_POSE_CLAMP_US or times_us.max() > last + MAX_POSE_CLAMP_US:
            raise ValueError(f"times {times_us.min()}..{times_us.max()} µs lie outside the poses {first}..{last} µs")
        seconds = (np.clip(times_us, first, last) - first) / 1e6
        position = np.stack([np.interp(seconds, self._knots_s, self._position[:, k]) for k in range(3)], axis=1)
        return position, self._slerp(seconds)


def _motion_compensate(
    xyz: npt.NDArray[np.float64], pose_times_us: npt.NDArray[np.int64], track: _PoseTrack, end_us: int
) -> Tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Points in the IMU frame at their pose times -> the IMU frame at ``end_us``; and the IMU-to-global pose there."""
    # the points of a column of a spinning LiDAR share a time and so a pose
    times_us, column = np.unique(pose_times_us, return_inverse=True)
    position, rotation = track.at(times_us)
    world = rotation[column].apply(xyz) + position[column]
    end_position, end_rotation = track.at(np.array([end_us]))
    imu_to_global_at_end = np.eye(4)
    imu_to_global_at_end[:3, :3] = end_rotation.as_matrix()[0]
    imu_to_global_at_end[:3, 3] = end_position[0]
    return end_rotation.inv().apply(world - end_position[0]), imu_to_global_at_end
