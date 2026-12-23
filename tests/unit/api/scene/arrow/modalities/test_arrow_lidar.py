"""Tests for ArrowLidarReader's lookup by time: which of a sweep's two times it is found by."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pyarrow as pa
import pytest

from py123d.api.scene.arrow.modalities.arrow_lidar import ArrowLidarReader, ArrowLidarWriter
from py123d.datatypes import Timestamp
from py123d.datatypes.sensors.lidar import Lidar, LidarID, LidarMergedMetadata, LidarMetadata, LidarPointsPosedAt

from ...conftest import make_log_metadata

SWEEP_US = 50_000
#: one sweep ends where the next starts, as with a Lidar whose every sweep is kept
ENDS_US = [100_000, 150_000, 200_000, 250_000]
CRITERIA = ["exact", "nearest", "forward", "backward"]


def _merged(
    points_posed_at: Optional[LidarPointsPosedAt], second: Optional[LidarPointsPosedAt] = None
) -> LidarMergedMetadata:
    """The metadata of a merged table of one Lidar, or of two when ``second`` is given."""
    lidars = {LidarID.LIDAR_TOP: LidarMetadata("top", LidarID.LIDAR_TOP, points_posed_at=points_posed_at)}
    if second is not None:
        lidars[LidarID.LIDAR_FRONT] = LidarMetadata("front", LidarID.LIDAR_FRONT, points_posed_at=second)
    return LidarMergedMetadata(lidars)


def _write_table(log_dir: Path, metadata: LidarMergedMetadata, windows_us: List[Tuple[int, int]]) -> pa.Table:
    """A Lidar table with one sweep per ``(start, end)`` window."""
    log_dir.mkdir(parents=True, exist_ok=True)
    writer = ArrowLidarWriter(log_dir, metadata, make_log_metadata(), lidar_store_option="binary", lidar_codec="ipc")
    for start_us, end_us in windows_us:
        writer.write_modality(
            Lidar(
                timestamp=Timestamp.from_us(start_us),
                timestamp_end=Timestamp.from_us(end_us),
                metadata=metadata,
                point_cloud_3d=np.zeros((3, 3), dtype=np.float32),
                point_cloud_features={},
            )
        )
    writer.close()
    return pa.ipc.open_file(str(log_dir / f"{metadata.modality_key}.arrow")).read_all()


def _end_us_at(time_us: int, table: pa.Table, metadata: LidarMergedMetadata, criteria: str) -> Optional[int]:
    """The end of the sweep found at ``time_us``, None if none is found."""
    lidar = ArrowLidarReader.read_at_timestamp(Timestamp.from_us(time_us), table, metadata, "test-dataset", criteria)
    return None if lidar is None else lidar.timestamp_end.time_us


class TestArrowLidarReaderTimestampColumn:
    def test_sweeps_posed_at_their_end_are_looked_up_by_their_end(self):
        metadata = _merged(LidarPointsPosedAt.SWEEP_END)
        assert ArrowLidarReader.timestamp_column(metadata) == "lidar.lidar_merged.end_timestamp_us"

    @pytest.mark.parametrize(
        "points_posed_at",
        [None, LidarPointsPosedAt.SWEEP_START, LidarPointsPosedAt.SYNC_EGO_STATE, LidarPointsPosedAt.POINT_TIME],
    )
    def test_other_sweeps_are_looked_up_by_their_start(self, points_posed_at: Optional[LidarPointsPosedAt]):
        assert ArrowLidarReader.timestamp_column(_merged(points_posed_at)) == "lidar.lidar_merged.timestamp_us"

    def test_a_table_of_lidars_posed_at_different_moments_is_looked_up_by_start(self):
        metadata = _merged(LidarPointsPosedAt.SWEEP_END, second=LidarPointsPosedAt.POINT_TIME)
        assert ArrowLidarReader.timestamp_column(metadata) == "lidar.lidar_merged.timestamp_us"

    def test_a_table_of_one_lidar(self):
        metadata = LidarMetadata("top", LidarID.LIDAR_TOP, points_posed_at=LidarPointsPosedAt.SWEEP_END)
        assert ArrowLidarReader.timestamp_column(metadata) == "lidar.lidar_top.end_timestamp_us"


class TestArrowLidarReaderReadAtTimestamp:
    """A sweep whose points are in the pose at its end has that time in common with its boxes and its ego state, and is
    found by it. The next sweep starts at that time and must not be found in its place."""

    @pytest.mark.parametrize("criteria", CRITERIA)
    def test_a_sweep_posed_at_its_end_is_found_by_its_end(self, tmp_path: Path, criteria: str):
        metadata = _merged(LidarPointsPosedAt.SWEEP_END)
        table = _write_table(tmp_path, metadata, [(end_us - SWEEP_US, end_us) for end_us in ENDS_US])
        assert [_end_us_at(end_us, table, metadata, criteria) for end_us in ENDS_US] == ENDS_US

    def test_the_start_of_the_first_sweep_posed_at_its_end_finds_none(self, tmp_path: Path):
        metadata = _merged(LidarPointsPosedAt.SWEEP_END)
        table = _write_table(tmp_path, metadata, [(end_us - SWEEP_US, end_us) for end_us in ENDS_US])
        assert _end_us_at(ENDS_US[0] - SWEEP_US, table, metadata, "exact") is None

    @pytest.mark.parametrize("criteria", CRITERIA)
    @pytest.mark.parametrize("points_posed_at", [None, LidarPointsPosedAt.SWEEP_START])
    def test_other_sweeps_are_found_by_their_start(
        self, tmp_path: Path, points_posed_at: Optional[LidarPointsPosedAt], criteria: str
    ):
        metadata = _merged(points_posed_at)
        table = _write_table(tmp_path, metadata, [(end_us - SWEEP_US, end_us) for end_us in ENDS_US])
        found = [_end_us_at(end_us - SWEEP_US, table, metadata, criteria) for end_us in ENDS_US]
        assert found == ENDS_US
