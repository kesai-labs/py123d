"""What parsers state in their ``LidarMetadata`` about how they store their sweeps."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from py123d.datatypes.sensors.lidar import LidarID, LidarPointsPosedAt


def test_av2_sweeps_are_in_the_pose_at_their_start(tmp_path: Path):
    pd = pytest.importorskip("pandas")
    from py123d.parser.av2.av2_sensor_parser import _get_av2_lidar_merged_metadata

    (tmp_path / "calibration").mkdir()
    pose = {"qw": 1.0, "qx": 0.0, "qy": 0.0, "qz": 0.0, "tx_m": 1.0, "ty_m": 0.0, "tz_m": 1.6}
    rows = [{"sensor_name": name, **pose} for name in ("up_lidar", "down_lidar")]
    pd.DataFrame(rows).to_feather(tmp_path / "calibration" / "egovehicle_SE3_sensor.feather")
    metadata = _get_av2_lidar_merged_metadata(tmp_path)
    assert [m.points_posed_at for m in metadata.values()] == [LidarPointsPosedAt.SWEEP_START] * 2


def test_nuscenes_sweeps_are_in_the_pose_at_their_end():
    pytest.importorskip("nuscenes")
    from py123d.parser.nuscenes.utils.nuscenes_extraction import get_nuscenes_lidar_merged_metadata

    class Nusc:
        records = {
            "sample": {"data": {"LIDAR_TOP": "sweep"}},
            "sample_data": {"calibrated_sensor_token": "calibration"},
            "calibrated_sensor": {"rotation": [1.0, 0.0, 0.0, 0.0], "translation": [0.9, 0.0, 1.8]},
        }

        def get(self, table: str, token: str):
            return self.records[table]

    metadata = get_nuscenes_lidar_merged_metadata(Nusc(), {"first_sample_token": "sample"})
    assert metadata[LidarID.LIDAR_TOP].points_posed_at is LidarPointsPosedAt.SWEEP_END


def test_a_nuplan_sweep_ends_at_its_time_stamp():
    from py123d.parser.nuplan.nuplan_sensor_io import nuplan_sweep_times

    start, end = nuplan_sweep_times(1_000_000)
    assert (start.time_us, end.time_us) == (950_000, 1_000_000)


class TestNuplanParsers:
    """Both parsers, with and without the sync table; they need the nuPlan devkit."""

    STAMP_US = 1_000_000

    @pytest.fixture(autouse=True)
    def _devkit(self):
        pytest.importorskip("nuplan")

    @pytest.fixture
    def sensor_root(self, tmp_path: Path) -> Path:
        (tmp_path / "log" / "MergedPointCloud").mkdir(parents=True)
        (tmp_path / "log" / "MergedPointCloud" / "sweep.pcd").touch()
        return tmp_path

    @staticmethod
    def _times(lidar) -> tuple:
        end = lidar.end_timestamp if hasattr(lidar, "end_timestamp") else lidar.timestamp_end
        start = lidar.start_timestamp if hasattr(lidar, "start_timestamp") else lidar.timestamp
        return start.time_us, end.time_us

    def _check(self, sweeps) -> None:
        assert [self._times(sweep) for sweep in sweeps] == [(self.STAMP_US - 50_000, self.STAMP_US)]

    def test_sweeps_are_in_the_pose_at_their_end(self, sensor_root: Path):
        from py123d.parser.nuplan.nuplan_parser import _get_nuplan_lidar_merged_metadata

        metadata = _get_nuplan_lidar_merged_metadata(sensor_root, "log")
        assert {m.points_posed_at for m in metadata.values()} == {LidarPointsPosedAt.SWEEP_END}

    def test_parser(self, sensor_root: Path, monkeypatch: pytest.MonkeyPatch):
        from py123d.parser.nuplan import nuplan_parser

        filename = "log/MergedPointCloud/sweep.pcd"
        metadata = nuplan_parser._get_nuplan_lidar_merged_metadata(sensor_root, "log")
        lidar_pc = SimpleNamespace(timestamp=self.STAMP_US, filename=filename)
        self._check([nuplan_parser._extract_nuplan_lidar_data(lidar_pc, sensor_root, metadata)])

        rows = [{"timestamp": self.STAMP_US, "filename": filename}]
        monkeypatch.setattr(nuplan_parser, "iter_all_lidar_pc_from_db", lambda _: rows)
        log_parser = nuplan_parser.NuplanLogParser("nuplan_val", Path("log.db"), sensor_root, sensor_root)
        self._check(log_parser._iter_lidars(metadata))

    def test_tar_parser(self, monkeypatch: pytest.MonkeyPatch):
        from py123d.parser.nuplan import nuplan_tar_parser

        members = {"sweep.pcd": ("archive.tar", 0, 1)}
        log_parser = object.__new__(nuplan_tar_parser.NuplanTarLogParser)
        metadata = log_parser._get_lidar_merged_metadata({"MergedPointCloud"})
        assert {m.points_posed_at for m in metadata.values()} == {LidarPointsPosedAt.SWEEP_END}
        log_parser._source_log_path = Path("log.db")
        monkeypatch.setattr(nuplan_tar_parser.NuplanTarLogParser, "_read_member", lambda *_: b"")
        monkeypatch.setattr(nuplan_tar_parser.NuplanTarLogParser, "_ensure_members", lambda _: (members, set()))
        monkeypatch.setattr(
            nuplan_tar_parser, "_pcd_bytes_to_point_cloud", lambda _: (np.zeros((1, 3), np.float32), {})
        )
        rows = [{"timestamp": self.STAMP_US, "filename": "sweep.pcd"}]
        monkeypatch.setattr(nuplan_tar_parser, "iter_all_lidar_pc_from_db", lambda _: rows)

        lidar_pc = SimpleNamespace(timestamp=self.STAMP_US, filename="sweep.pcd")
        self._check([log_parser._extract_lidar(lidar_pc, metadata, members)])
        self._check(log_parser._iter_lidars(metadata))


def test_zod_publishes_the_extrinsic_of_its_roof_lidar_only():
    from py123d.parser.zod.utils.zod_utils import zod_lidar_merged_metadata

    metadata = zod_lidar_merged_metadata(np.eye(4))
    assert {i: m.extrinsic_is_known for i, m in metadata.items()} == {
        LidarID.LIDAR_TOP: True,
        LidarID.LIDAR_SIDE_RIGHT: False,
        LidarID.LIDAR_SIDE_LEFT: False,
    }


def test_nureasoning_publishes_no_lidar_extrinsics():
    from py123d.parser.nureasoning.nureasoning_parser import _get_nureasoning_lidar_merged_metadata

    metadata = _get_nureasoning_lidar_merged_metadata()
    assert len(metadata) > 0
    assert not any(m.extrinsic_is_known for m in metadata.values())
