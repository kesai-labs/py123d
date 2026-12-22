"""Tests of the nuPlan parser that reads the sensor tar archives (they need the nuPlan devkit)."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Tuple

import numpy as np
import pytest

from py123d.datatypes.sensors.lidar import LidarPointsPosedAt

STAMP_US = 1_000_000


class TestNuplanTarLogParserLidars:
    """The LiDAR sweeps of the nuPlan tar parser, with and without the sync table."""

    @pytest.fixture(autouse=True)
    def _devkit(self) -> None:
        pytest.importorskip("nuplan")

    def test_sweeps_are_in_the_pose_at_their_end_and_end_at_their_time_stamp(
        self, monkeypatch: pytest.MonkeyPatch, sweep_times: Callable[[Any], Tuple[int, int]]
    ) -> None:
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
        rows = [{"timestamp": STAMP_US, "filename": "sweep.pcd"}]
        monkeypatch.setattr(nuplan_tar_parser, "iter_all_lidar_pc_from_db", lambda _: rows)

        lidar_pc = SimpleNamespace(timestamp=STAMP_US, filename="sweep.pcd")
        expected = [(STAMP_US - 50_000, STAMP_US)]
        assert [sweep_times(log_parser._extract_lidar(lidar_pc, metadata, members))] == expected
        assert [sweep_times(s) for s in log_parser._iter_lidars(metadata)] == expected
