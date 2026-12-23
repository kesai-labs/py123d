"""Tests of the nuPlan parser (they need the nuPlan devkit)."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Tuple

import pytest

from py123d.datatypes.sensors.lidar import LidarPointsPosedAt

STAMP_US = 1_000_000


class TestNuplanParserLidars:
    """The LiDAR sweeps of the nuPlan parser, with and without the sync table."""

    @pytest.fixture(autouse=True)
    def _devkit(self) -> None:
        pytest.importorskip("nuplan")

    @pytest.fixture
    def sensor_root(self, tmp_path: Path) -> Path:
        (tmp_path / "log" / "MergedPointCloud").mkdir(parents=True)
        (tmp_path / "log" / "MergedPointCloud" / "sweep.pcd").touch()
        return tmp_path

    def test_sweeps_are_in_the_pose_at_their_end(self, sensor_root: Path) -> None:
        from py123d.parser.nuplan.nuplan_parser import _get_nuplan_lidar_merged_metadata

        metadata = _get_nuplan_lidar_merged_metadata(sensor_root, "log")
        assert {m.points_posed_at for m in metadata.values()} == {LidarPointsPosedAt.SWEEP_END}

    def test_a_sweep_ends_at_its_time_stamp(
        self,
        sensor_root: Path,
        monkeypatch: pytest.MonkeyPatch,
        sweep_times: Callable[[Any], Tuple[int, int]],
    ) -> None:
        from py123d.parser.nuplan import nuplan_parser

        filename = "log/MergedPointCloud/sweep.pcd"
        metadata = nuplan_parser._get_nuplan_lidar_merged_metadata(sensor_root, "log")
        lidar_pc = SimpleNamespace(timestamp=STAMP_US, filename=filename)
        sweep = nuplan_parser._extract_nuplan_lidar_data(lidar_pc, sensor_root, metadata)
        assert sweep_times(sweep) == (STAMP_US - 50_000, STAMP_US)

        rows = [{"timestamp": STAMP_US, "filename": filename}]
        monkeypatch.setattr(nuplan_parser, "iter_all_lidar_pc_from_db", lambda _: rows)
        log_parser = nuplan_parser.NuplanLogParser("nuplan_val", Path("log.db"), sensor_root, sensor_root)
        assert [sweep_times(s) for s in log_parser._iter_lidars(metadata)] == [(STAMP_US - 50_000, STAMP_US)]
