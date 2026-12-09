"""Tests for the LiDAR sweep reader: motion compensation to the sweep end, per-point LiDAR ids, ego points, the box
rows' sweeps and the storage facts with their fallback by dataset name for logs written before them.

The logs are written with :class:`ArrowLogWriter`. The rig drives along x at 10 m/s while turning at 0.5 rad/s, so the
pose at any time is known in closed form, and the log's ego states (one per sync row) interpolate to it exactly.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pytest

from py123d.api.scene.arrow.arrow_log_writer import ArrowLogWriter
from py123d.api.scene.arrow.lidar_sweeps import (
    box_detection_sweeps,
    ego_box,
    lidar_extrinsic_is_known,
    read_lidar_sweep,
    sweep_period_us,
)
from py123d.api.scene.arrow.utils.log_writer_config import LogWriterConfig
from py123d.datatypes import Timestamp
from py123d.datatypes.detections.box_detections import BoxDetectionsSE3
from py123d.datatypes.sensors.lidar import (
    Lidar,
    LidarFeature,
    LidarID,
    LidarMergedMetadata,
    LidarMetadata,
    LidarPointsPosedAt,
)
from py123d.datatypes.vehicle_state.ego_state import EgoStateSE3
from py123d.datatypes.vehicle_state.ego_state_metadata import EgoStateSE3Metadata
from py123d.geometry.pose import PoseSE3
from py123d.parser.base_dataset_parser import ModalitiesSync

from ..conftest import make_box_detections_metadata, make_log_metadata

SYNC_EGO_STATE = LidarPointsPosedAt.SYNC_EGO_STATE
POINT_TIME = LidarPointsPosedAt.POINT_TIME
SWEEP_START = LidarPointsPosedAt.SWEEP_START
SPEED_M_S = 10.0
YAW_RATE_RAD_S = 0.5
SWEEP_US = 100_000
#: the ego state of a sync row lies this far into its sweep (as WOD's, mid-spin)
POSE_INTO_SWEEP_US = 50_000
NUM_SWEEPS = 4
WORLD_POINTS = np.array([[20.0, 3.0, 0.5], [-8.0, -6.0, 1.0], [5.0, 12.0, -0.3], [30.0, -1.0, 2.0]])


def _pose_matrix(time_us: int) -> np.ndarray:
    """Rig-to-world at ``time_us``: position along x, yaw growing linearly."""
    t = time_us / 1e6
    c, s = np.cos(YAW_RATE_RAD_S * t), np.sin(YAW_RATE_RAD_S * t)
    matrix = np.eye(4)
    matrix[:2, :2] = [[c, -s], [s, c]]
    matrix[0, 3] = SPEED_M_S * t
    return matrix


def _world_to_rig(points: np.ndarray, time_us: int) -> np.ndarray:
    matrix = _pose_matrix(time_us)
    return (points - matrix[:3, 3]) @ matrix[:3, :3]


def _sweep_start_us(index: int) -> int:
    return index * SWEEP_US


def _ego_metadata(center_z: float = 0.45) -> EgoStateSE3Metadata:
    return EgoStateSE3Metadata(
        vehicle_name="test_vehicle",
        width=2.0,
        length=4.6,
        height=1.6,
        wheel_base=2.8,
        center_to_imu_se3=PoseSE3(x=1.3, y=0.1, z=center_z, qw=1.0, qx=0.0, qy=0.0, qz=0.0),
        rear_axle_to_imu_se3=PoseSE3.identity(),
    )


def _ego_state(time_us: int, metadata: EgoStateSE3Metadata) -> EgoStateSE3:
    return EgoStateSE3.from_imu(
        imu_se3=PoseSE3.from_transformation_matrix(_pose_matrix(time_us)),
        metadata=metadata,
        timestamp=Timestamp.from_us(time_us),
    )


def _write_log(
    tmp_path: Path,
    dataset: str,
    lidar_metadata: LidarMergedMetadata,
    points_and_features: List[Tuple[np.ndarray, dict]],
    ego_metadata: Optional[EgoStateSE3Metadata] = None,
    box_rows_without_sweep: int = 0,
) -> Path:
    """A log with one sync row per sweep (its ego state ``POSE_INTO_SWEEP_US`` into the sweep, and a box row), then
    ``box_rows_without_sweep`` sync rows with an ego state and a box row but no sweep."""
    ego_metadata = ego_metadata or _ego_metadata()
    log_metadata = make_log_metadata(dataset=dataset, split=f"{dataset}_train")
    writer = ArrowLogWriter(
        LogWriterConfig(lidar_store_option="binary", lidar_codec="ipc", write_route=False),
        logs_root=tmp_path,
        sensors_root=tmp_path,
    )
    writer.reset(log_metadata)
    box_metadata = make_box_detections_metadata()
    for index, (xyz, features) in enumerate(points_and_features):
        start_us = _sweep_start_us(index)
        pose_us = start_us + POSE_INTO_SWEEP_US
        lidar = Lidar(
            timestamp=Timestamp.from_us(start_us),
            timestamp_end=Timestamp.from_us(start_us + SWEEP_US),
            metadata=lidar_metadata,
            point_cloud_3d=xyz.astype(np.float32),
            point_cloud_features=features,
        )
        boxes = BoxDetectionsSE3(box_detections=[], timestamp=Timestamp.from_us(pose_us), metadata=box_metadata)
        writer.write_sync(ModalitiesSync(Timestamp.from_us(pose_us), [_ego_state(pose_us, ego_metadata), lidar, boxes]))
    for extra in range(box_rows_without_sweep):
        pose_us = _sweep_start_us(len(points_and_features) + extra) + POSE_INTO_SWEEP_US
        boxes = BoxDetectionsSE3(box_detections=[], timestamp=Timestamp.from_us(pose_us), metadata=box_metadata)
        writer.write_sync(ModalitiesSync(Timestamp.from_us(pose_us), [_ego_state(pose_us, ego_metadata), boxes]))
    writer.close()
    return tmp_path / log_metadata.split / log_metadata.log_name


def _merged(**fields) -> LidarMergedMetadata:
    top = LidarMetadata(lidar_name="top", lidar_id=LidarID.LIDAR_TOP, **fields)
    return LidarMergedMetadata({LidarID.LIDAR_TOP: top})


def _compensated_sweeps() -> List[Tuple[np.ndarray, dict]]:
    """Every sweep's points in the rig pose of its sync row's ego state."""
    return [(_world_to_rig(WORLD_POINTS, _sweep_start_us(i) + POSE_INTO_SWEEP_US), {}) for i in range(NUM_SWEEPS)]


def _sweeps_posed_at_start() -> List[Tuple[np.ndarray, dict]]:
    """Every sweep's points in the rig pose at its start, ``POSE_INTO_SWEEP_US`` before its sync row's ego state."""
    return [(_world_to_rig(WORLD_POINTS, _sweep_start_us(i)), {}) for i in range(NUM_SWEEPS)]


def _point_times_us(index: int) -> np.ndarray:
    return _sweep_start_us(index) + np.array([0, 30_000, 70_000, SWEEP_US])


def _raw_sweeps() -> List[Tuple[np.ndarray, dict]]:
    """Every point in the rig pose at its own capture time, which the sweep stores."""
    sweeps = []
    for i in range(NUM_SWEEPS):
        times_us = _point_times_us(i)
        xyz = np.stack([_world_to_rig(p[None], int(t))[0] for p, t in zip(WORLD_POINTS, times_us)])
        sweeps.append((xyz, {LidarFeature.TIMESTAMPS.serialize(): times_us}))
    return sweeps


def _expected_at_end(index: int) -> np.ndarray:
    return _world_to_rig(WORLD_POINTS, _sweep_start_us(index) + SWEEP_US)


class TestMotionCompensation:
    def test_points_stored_in_the_sync_ego_pose_come_back_in_the_rig_at_the_sweep_end(self, tmp_path: Path):
        log_dir = _write_log(tmp_path, "test-dataset", _merged(points_posed_at=SYNC_EGO_STATE), _compensated_sweeps())
        sweep = read_lidar_sweep(log_dir, 1)
        assert (sweep.start_us, sweep.end_us) == (_sweep_start_us(1), _sweep_start_us(1) + SWEEP_US)
        np.testing.assert_allclose(sweep.xyz, _expected_at_end(1), atol=1e-4)

    def test_the_pose_the_points_are_given_in(self, tmp_path: Path):
        """The IMU-to-global pose at the sweep's end, which places the points in the world."""
        log_dir = _write_log(tmp_path, "test-dataset", _merged(points_posed_at=SYNC_EGO_STATE), _compensated_sweeps())
        sweep = read_lidar_sweep(log_dir, 1)
        np.testing.assert_allclose(sweep.imu_to_global_at_end, _pose_matrix(sweep.end_us), atol=1e-9)
        world = sweep.xyz @ sweep.imu_to_global_at_end[:3, :3].T + sweep.imu_to_global_at_end[:3, 3]
        np.testing.assert_allclose(world, WORLD_POINTS, atol=1e-4)

    def test_points_stored_at_their_own_time_come_back_in_the_rig_at_the_sweep_end(self, tmp_path: Path):
        log_dir = _write_log(tmp_path, "test-dataset", _merged(points_posed_at=POINT_TIME), _raw_sweeps())
        sweep = read_lidar_sweep(log_dir, 1)
        np.testing.assert_allclose(sweep.xyz, _expected_at_end(1), atol=1e-4)
        np.testing.assert_array_equal(sweep.timestamps_us, _point_times_us(1))

    def test_points_stored_in_the_pose_at_the_sweep_start_come_back_in_the_rig_at_the_sweep_end(self, tmp_path: Path):
        log_dir = _write_log(tmp_path, "test-dataset", _merged(points_posed_at=SWEEP_START), _sweeps_posed_at_start())
        np.testing.assert_allclose(read_lidar_sweep(log_dir, 1).xyz, _expected_at_end(1), atol=1e-4)

    def test_the_caller_s_poses_replace_the_log_s(self, tmp_path: Path):
        """With the caller's track of a rig standing still, the points stay where they are stored."""
        log_dir = _write_log(tmp_path, "test-dataset", _merged(points_posed_at=POINT_TIME), _raw_sweeps())
        times_us = np.array([0, NUM_SWEEPS * SWEEP_US])
        poses = np.stack([PoseSE3.identity().array] * 2)
        sweep = read_lidar_sweep(log_dir, 1, imu_se3=(times_us, poses))
        np.testing.assert_allclose(sweep.xyz, _raw_sweeps()[1][0], atol=1e-5)

    def test_points_stored_at_their_own_time_need_their_times(self, tmp_path: Path):
        sweeps = [(xyz, {}) for xyz, _ in _raw_sweeps()]
        log_dir = _write_log(tmp_path, "test-dataset", _merged(points_posed_at=POINT_TIME), sweeps)
        with pytest.raises(ValueError, match="capture time"):
            read_lidar_sweep(log_dir, 1)


class TestFallbackByDatasetName:
    """Logs written before the storage facts carry none: the reader takes them from the dataset's name."""

    def test_a_dataset_that_stores_raw_sweeps(self, tmp_path: Path):
        log_dir = _write_log(tmp_path, "physical-ai-av", _merged(), _raw_sweeps())
        np.testing.assert_allclose(read_lidar_sweep(log_dir, 1).xyz, _expected_at_end(1), atol=1e-4)

    def test_a_dataset_that_stores_compensated_sweeps(self, tmp_path: Path):
        log_dir = _write_log(tmp_path, "wod-perception", _merged(), _compensated_sweeps())
        np.testing.assert_allclose(read_lidar_sweep(log_dir, 1).xyz, _expected_at_end(1), atol=1e-4)

    def test_nuplan_stores_its_sweeps_in_the_pose_at_their_start(self, tmp_path: Path):
        log_dir = _write_log(tmp_path, "nuplan", _merged(), _sweeps_posed_at_start())
        np.testing.assert_allclose(read_lidar_sweep(log_dir, 1).xyz, _expected_at_end(1), atol=1e-4)

    def test_an_unknown_dataset_without_the_fact_is_refused(self, tmp_path: Path):
        log_dir = _write_log(tmp_path, "test-dataset", _merged(), _compensated_sweeps())
        with pytest.raises(ValueError, match="test-dataset"):
            read_lidar_sweep(log_dir, 1)

    def test_the_log_s_fact_wins_over_the_dataset_s(self, tmp_path: Path):
        log_dir = _write_log(tmp_path, "physical-ai-av", _merged(points_posed_at=SYNC_EGO_STATE), _compensated_sweeps())
        np.testing.assert_allclose(read_lidar_sweep(log_dir, 1).xyz, _expected_at_end(1), atol=1e-4)

    def test_sweep_period(self, tmp_path: Path):
        stated = _write_log(tmp_path / "a", "test-dataset", _merged(sweep_period_us=99_000), _compensated_sweeps())
        assert sweep_period_us(stated) == 99_000
        assert sweep_period_us(_write_log(tmp_path / "b", "test-dataset", _merged(), _compensated_sweeps())) is None
        old_zod = _write_log(tmp_path / "c", "zod", _merged(), _compensated_sweeps())
        assert sweep_period_us(old_zod) == 111_106

    def test_unknown_extrinsic(self, tmp_path: Path):
        unknown = _write_log(tmp_path / "a", "test-dataset", _merged(extrinsic_is_known=False), _compensated_sweeps())
        assert lidar_extrinsic_is_known(unknown) == {LidarID.LIDAR_TOP: False}
        known = _write_log(tmp_path / "b", "test-dataset", _merged(), _compensated_sweeps())
        assert lidar_extrinsic_is_known(known) == {LidarID.LIDAR_TOP: True}
        old_nuplan = _write_log(tmp_path / "c", "nuplan", _merged(), _compensated_sweeps())
        assert lidar_extrinsic_is_known(old_nuplan) == {LidarID.LIDAR_TOP: False}

    def test_a_nuplan_log_written_with_the_old_vehicle_centre_reads_as_a_new_one(self, tmp_path: Path):
        from py123d.parser.nuplan.utils.nuplan_constants import NUPLAN_EGO_STATE_SE3_METADATA as NUPLAN_EGO

        old = _write_log(
            tmp_path / "a", "nuplan", _merged(), _compensated_sweeps(), ego_metadata=_ego_metadata(center_z=0.45)
        )
        new = _write_log(
            tmp_path / "b",
            "nuplan",
            _merged(),
            _compensated_sweeps(),
            ego_metadata=_ego_metadata(center_z=NUPLAN_EGO.center_to_imu_se3.z),
        )
        np.testing.assert_array_equal(ego_box(old), ego_box(new))


class TestLidarIds:
    def test_the_ids_the_sweep_stores(self, tmp_path: Path):
        metadata = LidarMergedMetadata(
            {
                LidarID.LIDAR_TOP: LidarMetadata("top", LidarID.LIDAR_TOP, points_posed_at=SYNC_EGO_STATE),
                LidarID.LIDAR_FRONT: LidarMetadata("front", LidarID.LIDAR_FRONT, points_posed_at=SYNC_EGO_STATE),
            }
        )
        ids = np.array([LidarID.LIDAR_TOP, LidarID.LIDAR_FRONT, LidarID.LIDAR_FRONT, LidarID.LIDAR_TOP], np.uint8)
        sweeps = [(xyz, {LidarFeature.IDS.serialize(): ids}) for xyz, _ in _compensated_sweeps()]
        log_dir = _write_log(tmp_path, "test-dataset", metadata, sweeps)
        np.testing.assert_array_equal(read_lidar_sweep(log_dir, 1).lidar_ids, ids)

    def test_a_merged_sweep_without_ids_of_one_lidar(self, tmp_path: Path):
        log_dir = _write_log(tmp_path, "test-dataset", _merged(points_posed_at=SYNC_EGO_STATE), _compensated_sweeps())
        np.testing.assert_array_equal(
            read_lidar_sweep(log_dir, 1).lidar_ids, [int(LidarID.LIDAR_TOP)] * len(WORLD_POINTS)
        )

    def test_points_of_a_lidar_the_metadata_lacks_are_refused(self, tmp_path: Path):
        ids = np.full(len(WORLD_POINTS), LidarID.LIDAR_FRONT, np.uint8)
        sweeps = [(xyz, {LidarFeature.IDS.serialize(): ids}) for xyz, _ in _compensated_sweeps()]
        log_dir = _write_log(tmp_path, "test-dataset", _merged(points_posed_at=SYNC_EGO_STATE), sweeps)
        with pytest.raises(ValueError, match="metadata lacks"):
            read_lidar_sweep(log_dir, 1)

    def test_each_lidar_s_own_fact(self, tmp_path: Path):
        """One LiDAR stores its points at their own times, the other in the sync row's ego pose."""
        metadata = LidarMergedMetadata(
            {
                LidarID.LIDAR_TOP: LidarMetadata("top", LidarID.LIDAR_TOP, points_posed_at=POINT_TIME),
                LidarID.LIDAR_FRONT: LidarMetadata("front", LidarID.LIDAR_FRONT, points_posed_at=SYNC_EGO_STATE),
            }
        )
        ids = np.array([LidarID.LIDAR_TOP, LidarID.LIDAR_FRONT, LidarID.LIDAR_FRONT, LidarID.LIDAR_TOP], np.uint8)
        sweeps = []
        for (raw_xyz, features), (compensated_xyz, _) in zip(_raw_sweeps(), _compensated_sweeps()):
            xyz = np.where((ids == int(LidarID.LIDAR_TOP))[:, None], raw_xyz, compensated_xyz)
            sweeps.append((xyz, {**features, LidarFeature.IDS.serialize(): ids}))
        log_dir = _write_log(tmp_path, "test-dataset", metadata, sweeps)
        np.testing.assert_allclose(read_lidar_sweep(log_dir, 1).xyz, _expected_at_end(1), atol=1e-4)


class TestEgoPoints:
    def test_the_box_of_the_log_s_vehicle(self, tmp_path: Path):
        log_dir = _write_log(tmp_path, "test-dataset", _merged(points_posed_at=SYNC_EGO_STATE), _compensated_sweeps())
        # centre (1.3, 0.1, 0.45), 4.6 x 2.0 x 1.6 m
        np.testing.assert_allclose(ego_box(log_dir), [[-1.0, -0.9, -0.35], [3.6, 1.1, 1.25]])
        np.testing.assert_allclose(
            ego_box(log_dir, margin_m=0.2, ground_clearance_m=0.3), [[-1.2, -1.1, -0.05], [3.8, 1.3, 1.45]]
        )

    def test_the_points_in_the_box_are_dropped_where_they_are_stored(self, tmp_path: Path):
        """The box is tested on the points as stored: a point on the car stays on it however far the rig moves."""
        on_car = np.array([[3.0, 0.0, 0.5], [0.0, 0.5, 1.0]])
        sweeps = []
        for xyz, features in _raw_sweeps():
            times_us = features[LidarFeature.TIMESTAMPS.serialize()]
            sweeps.append((np.r_[xyz, on_car], {LidarFeature.TIMESTAMPS.serialize(): np.r_[times_us, times_us[:2]]}))
        log_dir = _write_log(tmp_path, "test-dataset", _merged(points_posed_at=POINT_TIME), sweeps)
        sweep = read_lidar_sweep(log_dir, 1, ego_box=ego_box(log_dir))
        np.testing.assert_allclose(sweep.xyz, _expected_at_end(1), atol=1e-4)
        np.testing.assert_array_equal(sweep.timestamps_us, _point_times_us(1))
        assert len(read_lidar_sweep(log_dir, 1).xyz) == len(WORLD_POINTS) + len(on_car)


class TestBoxDetectionSweeps:
    def test_each_box_row_gets_the_sweep_on_its_sync_row(self, tmp_path: Path):
        log_dir = _write_log(
            tmp_path, "test-dataset", _merged(points_posed_at=SYNC_EGO_STATE), _compensated_sweeps(),
            box_rows_without_sweep=2,
        )  # fmt: skip
        np.testing.assert_array_equal(box_detection_sweeps(log_dir), [0, 1, 2, 3, -1, -1])


class TestLidarMetadataFacts:
    def test_the_facts_survive_a_round_trip(self):
        metadata = LidarMetadata(
            "top", LidarID.LIDAR_TOP, points_posed_at=POINT_TIME, sweep_period_us=111_106, extrinsic_is_known=False
        )
        back = LidarMetadata.from_dict(metadata.to_dict())
        assert (back.points_posed_at, back.sweep_period_us, back.extrinsic_is_known) == (POINT_TIME, 111_106, False)

    def test_metadata_without_the_facts_is_written_as_before(self):
        metadata = LidarMetadata("top", LidarID.LIDAR_TOP)
        assert set(metadata.to_dict()) == {"lidar_name", "lidar_id", "lidar_to_imu_se3", "segmentation_label_class"}
        back = LidarMetadata.from_dict(metadata.to_dict())
        assert (back.points_posed_at, back.sweep_period_us, back.extrinsic_is_known) == (None, None, True)
