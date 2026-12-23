"""LiDAR sweeps of an Arrow log as their users need them: the points motion-compensated to the sweep's end in the IMU
(rig) frame, with each point's LiDAR, and the sweep that each box row belongs to.

How a log stores a sweep differs by dataset. Some store all points of a sweep at the pose of the ego state on its sync
row (PandaSet, WOD, KITTI-360, ZOD), some at the pose at the sweep's start (AV2) or end (nuScenes, nuPlan), others each
point at its own capture time (PAI-AV in both releases).
:class:`~py123d.datatypes.sensors.lidar.LidarMetadata` states it (``points_posed_at``), with the sensor's nominal sweep
period and whether its extrinsic is known. Logs written before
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

from py123d.api.scene.arrow.arrow_scene_api import ArrowSceneAPI
from py123d.api.scene.arrow.modalities.arrow_lidar import ArrowLidarReader
from py123d.api.scene.arrow.modalities.sync_utils import get_modality_table, get_sync_table
from py123d.datatypes import ModalityType, get_modality_key
from py123d.datatypes.sensors.lidar import LidarID, LidarMergedMetadata, LidarMetadata, LidarPointsPosedAt
from py123d.datatypes.vehicle_state.ego_state_metadata import EgoStateSE3Metadata
from py123d.geometry import PoseSE3, PoseSE3Index
from py123d.geometry.transform import abs_to_rel_points_3d_array, rel_to_abs_points_3d_array
from py123d.geometry.utils.rotation_utils import (
    get_rotation_matrices_from_quaternion_array,
    normalize_quaternion_array,
    slerp_quaternion_arrays,
)
from py123d.parser.nuplan.utils.nuplan_constants import NUPLAN_EGO_STATE_SE3_METADATA, NUPLAN_LIDAR_SWEEP_DURATION_US
from py123d.parser.zod.utils.zod_constants import ZOD_LIDAR_SWEEP_PERIOD_US

#: ``LidarMetadata.points_posed_at`` of the logs written before it, by dataset. Checked on converted logs of each
#: (8 Dec 2026): the ego state on a sweep's sync row lies at the time whose pose the points are in (0.0 ms off on WOD
#: and KITTI-360, 0.2 ms on PandaSet); PAI-AV's points carry their own times. AV2, nuScenes and nuPlan give a sweep in
#: the ego pose of its time stamp, which is its start on AV2 and its end on nuScenes and nuPlan (how that was measured:
#: ``nuplan_sweep_times``). AV2 and nuScenes logs converted asynchronously have an ego state there (0.0 ms off) but may
#: hold another one, or none, on the sweep's sync row. On nuPlan the ego state on a sweep's sync row (the ego pose its
#: lidar_pc row names) lies up to 5.5 ms from the time stamp, and the points follow the pose at the time stamp:
#: registering consecutive sweeps placed so leaves no residual that follows the ego states' offsets (slope 0.001 +-
#: 0.008, 0: time stamp, 1: ego state; 193 pairs, 9 logs), and parked cars lie in their boxes as they do at rest
#: (0.1 ms off, -2.5..5.7, 26 logs). nuPlan's sweeps and images do lie later than its ego poses say, by 20 ms for the
#: LiDAR's orientation (19..22, 56 logs). That is not corrected: the boxes share it.
POINTS_POSED_AT_BY_DATASET: Dict[str, LidarPointsPosedAt] = {
    "av2-sensor": LidarPointsPosedAt.SWEEP_START,
    "kitti360": LidarPointsPosedAt.SYNC_EGO_STATE,
    "nuplan": LidarPointsPosedAt.SWEEP_END,
    "nuscenes": LidarPointsPosedAt.SWEEP_END,
    "pandaset": LidarPointsPosedAt.SYNC_EGO_STATE,
    "wod-perception": LidarPointsPosedAt.SYNC_EGO_STATE,
    "wod_perception": LidarPointsPosedAt.SYNC_EGO_STATE,  # the name in logs written before the dataset's rename
    "zod": LidarPointsPosedAt.SYNC_EGO_STATE,
    "ncore": LidarPointsPosedAt.POINT_TIME,
    "physical-ai-av": LidarPointsPosedAt.POINT_TIME,
}
#: by how much logs state the start and end of their sweeps too late, by dataset. nuPlan logs hold the sweep's end as
#: its start unless they state ``SWEEP_END``, as they do since the parser was corrected.
SWEEP_TIMES_TOO_LATE_US_BY_DATASET: Dict[str, int] = {"nuplan": NUPLAN_LIDAR_SWEEP_DURATION_US}
#: ``LidarMetadata.sweep_period_us`` of the logs written before it, by dataset
SWEEP_PERIOD_US_BY_DATASET: Dict[str, int] = {"zod": ZOD_LIDAR_SWEEP_PERIOD_US}
#: the LiDARs whose extrinsics are stand-ins (``LidarMetadata.extrinsic_is_known`` False) in logs written before it, by
#: dataset. ZOD publishes the extrinsic of its roof LiDAR only, which its side LiDARs carry too.
EXTRINSIC_UNKNOWN_BY_DATASET: Dict[str, Tuple[LidarID, ...]] = {
    "nuplan": tuple(LidarID),
    "nureasoning": tuple(LidarID),
    "zod": (LidarID.LIDAR_SIDE_LEFT, LidarID.LIDAR_SIDE_RIGHT),
}
#: the vehicle's centre height in the IMU frame where logs written before a correction hold another
EGO_CENTER_Z_BY_DATASET: Dict[str, float] = {"nuplan": NUPLAN_EGO_STATE_SE3_METADATA.center_to_imu_se3.z}
#: up to this far outside a pose track the motion at its nearest end is continued; further out is an error. The last
#: sweep of an AV2 or NCore log ends 100 ms after the log's last ego state. Predicting poses of converted logs of 9
#: datasets 100 ms ahead this way is off by a median of 3-12 mm per dataset (14 Dec 2026).
MAX_POSE_EXTRAPOLATION_US = 200_000
#: the motion that is continued is taken over at least this long, so that two poses close in time do not set it
MIN_EXTRAPOLATION_BASELINE_US = 50_000
#: a box row belongs to the sweep whose points are in the pose of the same time, up to rounding
BOX_TIME_TOLERANCE_US = 1_000


@dataclass(frozen=True)
class LidarSweep:
    """One LiDAR sweep, motion-compensated to its end (KITTI-360: not within the sweep, see
    :func:`read_lidar_sweep`)."""

    xyz: npt.NDArray[np.float64]
    """``[n, 3]`` the points in the IMU frame at ``end_us``."""

    intensity: Optional[npt.NDArray[np.uint8]]
    """``[n]`` intensity, if the log stores it."""

    lidar_ids: npt.NDArray[np.uint8]
    """``[n]`` the :class:`~py123d.datatypes.sensors.lidar.LidarID` of the LiDAR that measured each point."""

    timestamps_us: Optional[npt.NDArray[np.int64]]
    """``[n]`` capture time of each point, if the log stores it."""

    start_us: int
    """Time of the sweep's start in microseconds."""

    end_us: int
    """Time of the sweep's end in microseconds, the time ``xyz`` is compensated to."""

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
    the sweep's sync row, at the sweep's start or end, or at its own capture time) and brought back into the IMU frame
    at the sweep's end. Up to ``MAX_POSE_EXTRAPOLATION_US`` outside the pose track its motion is continued. With a
    single pose the rig is taken to stand still, which still places the points of a whole sweep stored in that pose.

    KITTI-360 gives its sweeps uncompensated and without a time per point. They are placed as a whole, with the pose in
    the middle of the sweep, and stay distorted by the ego motion during the sweep: by nothing straight ahead and by up
    to 50 ms of it behind the vehicle (about 0.5 m at 10 m/s).

    Where the points are stored in the pose of the ego state on the sweep's sync row (PandaSet, WOD, KITTI-360, ZOD),
    only sweeps that share a sync row with an ego state can be read. In logs converted with the default settings every
    sweep does; a log converted asynchronously with a thinned sync table (``target_iteration_stride`` or
    ``target_iteration_duration_s``) holds only every n-th sweep there.

    :param log_dir: The log directory.
    :param index: The row of the sweep in the LiDAR's table.
    :param lidar_id: The LiDAR table (default: the merged one).
    :param imu_se3: The poses to place the points with: times (µs) ``[m]`` and IMU-to-global poses ``[m, 7]`` as
        :class:`~py123d.geometry.PoseSE3Index`. Default: the log's ego states.
    :param ego_box: ``[2, 3]`` low and high corner of a box in the IMU frame (see :func:`ego_box`); the points stored
        inside it are dropped.
    :raises ValueError: If the log does not say how the sweep is stored and its dataset is not known, if the sweep
        holds points of a LiDAR its metadata lacks, if points stored in the pose of the sweep's sync row's ego state
        have no such row, if points stored at their own time have no time or only a single pose to compensate them
        with, or if a pose is needed far outside the pose track.
    :return: The sweep, its points in the IMU frame at its end.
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
    late_us = _sweep_times_too_late_us(lidar.lidar_metadatas, scene.dataset)
    start_us, end_us = lidar.timestamp_start.time_us - late_us, lidar.timestamp_end.time_us - late_us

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
    track = _PoseTrack(*(imu_se3 if imu_se3 is not None else _log_imu_se3(log_dir)))
    world = np.empty_like(stored)
    for point_lidar_id, posed in posed_at.items():
        points = lidar_ids == int(point_lidar_id)
        if not points.any():
            continue
        if posed is LidarPointsPosedAt.SYNC_EGO_STATE:
            ego_time_us, ego_imu_se3 = _sync_ego_state(log_dir, key, index)
            # The log's pose is taken from the row itself: ego states of several rows can share a time stamp.
            ego_track = track if imu_se3 is not None else _PoseTrack(ego_time_us, ego_imu_se3)
            world[points] = _imu_to_world(stored[points], ego_time_us, ego_track)
        elif posed is LidarPointsPosedAt.SWEEP_START:
            world[points] = _imu_to_world(stored[points], np.array([start_us]), track)
        elif posed is LidarPointsPosedAt.SWEEP_END:
            world[points] = _imu_to_world(stored[points], np.array([end_us]), track)
        elif timestamps_us is None:
            raise ValueError(f"{log_dir}: the points of {key} are stored at their capture time, which the log lacks")
        elif len(track) < 2:
            raise ValueError(
                f"{log_dir}: points stored at their capture time need at least two poses to compensate them"
            )
        else:
            world[points] = _imu_to_world(stored[points], timestamps_us[points], track)

    pose_at_end = PoseSE3.from_list(track.at(np.array([end_us]))[0].tolist())
    xyz = abs_to_rel_points_3d_array(pose_at_end, world)
    return LidarSweep(xyz, intensity, lidar_ids, timestamps_us, start_us, end_us, pose_at_end.transformation_matrix)


def box_detection_sweeps(
    log_dir: Union[Path, str], lidar_id: Union[LidarID, str] = LidarID.LIDAR_MERGED
) -> npt.NDArray[np.int64]:
    """``[n]`` for every row of the log's box detections, the row of its sweep in the LiDAR's table (-1: none, or
    several on its sync rows). A box row shows the objects as that sweep scanned them.

    Where the points of a sweep are in the pose at its start or end (``points_posed_at``), the box row's sweep is the
    one that starts or ends at the time of the boxes; the sync row of a log converted asynchronously can hold another
    sweep. Otherwise it is the sweep on the box row's sync row.

    :param log_dir: The log directory.
    :param lidar_id: The LiDAR table (default: the merged one).
    :return: ``[n]`` the sweep row of each box row, -1 where there is none.
    """
    log_dir = Path(log_dir)
    box_key = get_modality_key(ModalityType.BOX_DETECTIONS_SE3)
    lidar_key = get_modality_key(ModalityType.LIDAR, lidar_id)
    box_table, lidar_table = _table(log_dir, box_key), _table(log_dir, lidar_key)

    scene = ArrowSceneAPI(log_dir)
    metadatas = _lidar_metadatas(scene, lidar_id)
    late_us = _sweep_times_too_late_us(metadatas, scene.dataset)
    stated = {None if late_us else m.points_posed_at for m in metadatas.values()}
    facts = {POINTS_POSED_AT_BY_DATASET.get(scene.dataset) if fact is None else fact for fact in stated}
    if facts in ({LidarPointsPosedAt.SWEEP_START}, {LidarPointsPosedAt.SWEEP_END}):
        column = "timestamp_us" if facts == {LidarPointsPosedAt.SWEEP_START} else "end_timestamp_us"
        box_times_us = box_table[f"{box_key}.timestamp_us"].to_numpy()
        sweep_times_us = lidar_table[f"{lidar_key}.{column}"].to_numpy() - late_us
        return _nearest_rows(sweep_times_us, box_times_us, BOX_TIME_TOLERANCE_US)

    sweeps = np.full(box_table.num_rows, -1, np.int64)
    boxes, lidars, _ = _sync_pairs(log_dir, box_key, lidar_key)
    sweeps[boxes] = lidars
    return sweeps


def ego_box(
    log_dir: Union[Path, str], margin_m: float = 0.0, ground_clearance_m: float = 0.0
) -> npt.NDArray[np.float64]:
    """``[2, 3]`` low and high corner of the ego vehicle's box in the IMU frame, from the log's
    :class:`~py123d.datatypes.vehicle_state.ego_state_metadata.EgoStateSE3Metadata`.

    :param log_dir: The log directory.
    :param margin_m: Added to the box along, across and above the vehicle.
    :param ground_clearance_m: The box starts this far above the bottom of the vehicle (the road).
    :return: ``[2, 3]`` the low and the high corner.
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
    """The nominal time from one sweep of the LiDAR to the next, if the log or its dataset states one.

    :param log_dir: The log directory.
    :param lidar_id: The LiDAR table (default: the merged one).
    :return: The period in microseconds, or ``None``.
    """
    scene = ArrowSceneAPI(Path(log_dir))
    periods = {m.sweep_period_us for m in _lidar_metadatas(scene, lidar_id).values()} - {None}
    assert len(periods) <= 1, f"{log_dir}: the LiDARs of {lidar_id} have different sweep periods {periods}"
    return periods.pop() if periods else SWEEP_PERIOD_US_BY_DATASET.get(scene.dataset)


def lidar_extrinsic_is_known(
    log_dir: Union[Path, str], lidar_id: Union[LidarID, str] = LidarID.LIDAR_MERGED
) -> Dict[LidarID, bool]:
    """For each LiDAR (of a merged table: each it holds), whether its ``lidar_to_imu_se3`` is the real extrinsic.

    :param log_dir: The log directory.
    :param lidar_id: The LiDAR table (default: the merged one).
    :return: ``LidarID`` -> whether its extrinsic is known.
    """
    scene = ArrowSceneAPI(Path(log_dir))
    unknown = EXTRINSIC_UNKNOWN_BY_DATASET.get(scene.dataset, ())
    return {i: m.extrinsic_is_known and i not in unknown for i, m in _lidar_metadatas(scene, lidar_id).items()}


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
    late = _sweep_times_too_late_us(metadatas, dataset) > 0
    for lidar_id, metadata in metadatas.items():
        fact = None if late else metadata.points_posed_at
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


def _sweep_times_too_late_us(metadatas: Dict[LidarID, LidarMetadata], dataset: str) -> int:
    """By how much the log states the start and end of its sweeps too late (``SWEEP_TIMES_TOO_LATE_US_BY_DATASET``).
    What such a log states about ``points_posed_at``, if anything, goes by the wrong times and does not count either."""
    if any(m.points_posed_at not in (None, LidarPointsPosedAt.SWEEP_START) for m in metadatas.values()):
        return 0
    return SWEEP_TIMES_TOO_LATE_US_BY_DATASET.get(dataset, 0)


def _point_lidar_ids(
    ids: Optional[npt.NDArray[np.uint8]], metadatas: Dict[LidarID, LidarMetadata], num_points: int
) -> npt.NDArray[np.uint8]:
    """The stored per-point ids; without them, the only LiDAR of the sweep's metadata."""
    if ids is not None:
        return np.asarray(ids, np.uint8)
    if num_points == 0:
        return np.zeros(0, np.uint8)
    assert len(metadatas) == 1, f"a sweep of {len(metadatas)} LiDARs without per-point ids"
    return np.full(num_points, int(next(iter(metadatas))), np.uint8)


def _sync_pairs(
    log_dir: Path, from_key: str, to_key: str
) -> Tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """The rows of ``from_key`` that share sync rows with a single row of ``to_key``, that row, and the rows of
    ``from_key`` that share sync rows with several (left out of the pairs)."""
    sync = get_sync_table(log_dir)
    if from_key not in sync.column_names or to_key not in sync.column_names:
        return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.int64)
    pairs = sync.select([from_key, to_key]).drop_null()
    rows = np.unique(np.c_[pairs[from_key].to_numpy(), pairs[to_key].to_numpy()].astype(np.int64), axis=0)
    from_rows, count = np.unique(rows[:, 0], return_counts=True)
    several = from_rows[count > 1]
    single = ~np.isin(rows[:, 0], several)
    return rows[single, 0], rows[single, 1], several


def _nearest_rows(
    row_times_us: npt.NDArray[np.int64], times_us: npt.NDArray[np.int64], tolerance_us: int
) -> npt.NDArray[np.int64]:
    """``[n]`` for each time, the row whose time is nearest (-1: none within the tolerance)."""
    if len(row_times_us) == 0:
        return np.full(len(times_us), -1, np.int64)
    order = np.argsort(row_times_us, kind="stable")
    ordered = row_times_us[order]
    after = np.clip(np.searchsorted(ordered, times_us), 0, len(ordered) - 1)
    before = np.maximum(after - 1, 0)
    nearest = np.where(np.abs(times_us - ordered[before]) < np.abs(ordered[after] - times_us), before, after)
    return np.where(np.abs(ordered[nearest] - times_us) <= tolerance_us, order[nearest], -1)


def _sync_ego_state(log_dir: Path, lidar_key: str, index: int) -> Tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]]:
    """The ego state on the sync row of the sweep in row ``index``: its time ``[1]`` and IMU-to-global pose ``[1, 7]``
    (:class:`~py123d.geometry.PoseSE3Index`)."""
    ego_key = get_modality_key(ModalityType.EGO_STATE_SE3)
    lidar_rows, ego_rows, several = _sync_pairs(log_dir, lidar_key, ego_key)
    if index in several:
        raise ValueError(f"{log_dir}: row {index} of {lidar_key} shares sync rows with several ego states")
    found = np.flatnonzero(lidar_rows == index)
    if len(found) == 0:
        # No ego state nearby in its place: the one nearest the sweep's middle is its sync row's in converted logs of
        # WOD, KITTI-360 and ZOD, but on PandaSet not for 32 of 8,240 sweeps (103 logs, 21 Dec 2026).
        raise ValueError(
            f"{log_dir}: the sweep in row {index} of {lidar_key} shares no sync row with an ego state, whose pose its "
            f"points are stored in (SYNC_EGO_STATE). A log converted asynchronously with a thinned sync table "
            f"(target_iteration_stride or target_iteration_duration_s) holds only every n-th sweep there."
        )
    row = int(ego_rows[found[0]])
    times_us, poses = _log_imu_se3(log_dir)
    return times_us[row : row + 1], poses[row : row + 1]


def _log_imu_se3(log_dir: Path) -> Tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]]:
    """All ego states of the log: times ``[m]`` and IMU-to-global poses ``[m, 7]``
    (:class:`~py123d.geometry.PoseSE3Index`)."""
    ego_key = get_modality_key(ModalityType.EGO_STATE_SE3)
    table = _table(log_dir, ego_key)
    poses = table[f"{ego_key}.imu_se3"].combine_chunks().values.to_numpy().reshape(-1, len(PoseSE3Index))
    return table[f"{ego_key}.timestamp_us"].to_numpy(), poses


class _PoseTrack:
    """IMU-to-global poses over time, interpolated linearly in position and spherically in rotation. Outside the track
    the motion at its nearest end is continued for at most ``MAX_POSE_EXTRAPOLATION_US``; a single pose stays as it is.
    Of poses with the same time stamp the first counts."""

    def __init__(self, timestamps_us: npt.NDArray[np.int64], imu_se3: npt.NDArray[np.float64]) -> None:
        """
        :param timestamps_us: ``[m]`` times of the poses in microseconds.
        :param imu_se3: ``[m, 7]`` IMU-to-global poses, indexed by :class:`~py123d.geometry.PoseSE3Index`.
        """
        self._timestamps_us, first_rows = np.unique(np.asarray(timestamps_us, np.int64), return_index=True)
        self._imu_se3 = np.array(imu_se3, np.float64)[first_rows]
        quaternions = self._imu_se3[:, PoseSE3Index.QUATERNION]
        self._imu_se3[:, PoseSE3Index.QUATERNION] = normalize_quaternion_array(quaternions)

    def __len__(self) -> int:
        return len(self._timestamps_us)

    def at(self, times_us: npt.NDArray[np.int64]) -> npt.NDArray[np.float64]:
        """The poses at some times.

        :param times_us: ``[n]`` times in microseconds.
        :return: ``[n, 7]`` IMU-to-global poses, indexed by :class:`~py123d.geometry.PoseSE3Index`.
        :raises ValueError: If a time lies more than ``MAX_POSE_EXTRAPOLATION_US`` outside the track.
        """
        times_us = np.atleast_1d(np.asarray(times_us, np.int64))
        first, last = int(self._timestamps_us[0]), int(self._timestamps_us[-1])
        if times_us.min() < first - MAX_POSE_EXTRAPOLATION_US or times_us.max() > last + MAX_POSE_EXTRAPOLATION_US:
            raise ValueError(f"times {times_us.min()}..{times_us.max()} µs lie outside the poses {first}..{last} µs")
        if len(self) == 1:
            return np.repeat(self._imu_se3, len(times_us), axis=0)

        # the two poses whose motion gives each time: those around it; outside the track, its end and the nearest pose
        # at least the baseline away from it
        end = len(self) - 1
        before = np.clip(np.searchsorted(self._timestamps_us, times_us, side="right") - 1, 0, end - 1)
        after = before + 1
        baseline_us = MIN_EXTRAPOLATION_BASELINE_US
        head = np.searchsorted(self._timestamps_us, first + baseline_us, side="left")
        tail = np.searchsorted(self._timestamps_us, last - baseline_us, side="right") - 1
        after = np.where(times_us < first, min(int(head), end), after)
        before = np.where(times_us > last, max(int(tail), 0), before)

        start_us = self._timestamps_us[before]
        fraction = (times_us - start_us) / (self._timestamps_us[after] - start_us)  # outside [0, 1]: continued
        xyz = self._imu_se3[:, PoseSE3Index.XYZ]
        quaternions = self._imu_se3[:, PoseSE3Index.QUATERNION]
        poses = np.empty((len(times_us), len(PoseSE3Index)), np.float64)
        poses[:, PoseSE3Index.XYZ] = xyz[before] + fraction[:, None] * (xyz[after] - xyz[before])
        # the slerp continues the turn along the same great circle outside [0, 1]
        poses[:, PoseSE3Index.QUATERNION] = slerp_quaternion_arrays(quaternions[before], quaternions[after], fraction)
        return poses


def _imu_to_world(
    xyz: npt.NDArray[np.float64], pose_times_us: npt.NDArray[np.int64], track: _PoseTrack
) -> npt.NDArray[np.float64]:
    """Points in the IMU frame at their pose times (``[n]``, or ``[1]`` for all) -> the world."""
    # the points of a column of a spinning LiDAR share a time and so a pose
    times_us, column = np.unique(pose_times_us, return_inverse=True)
    poses = track.at(times_us)
    if len(poses) == 1:
        return rel_to_abs_points_3d_array(poses[0], xyz)
    column = column.reshape(-1)
    rotations = get_rotation_matrices_from_quaternion_array(poses[:, PoseSE3Index.QUATERNION])
    return np.einsum("nij,nj->ni", rotations[column], xyz) + poses[column][:, PoseSE3Index.XYZ]
