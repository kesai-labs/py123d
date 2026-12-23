"""Tests of the AV2 sensor parser."""

from pathlib import Path

import pytest

from py123d.datatypes.sensors.lidar import LidarPointsPosedAt


class TestGetAv2LidarMergedMetadata:
    """The LiDAR metadata of an AV2 sensor log."""

    def test_sweeps_are_in_the_pose_at_their_start(self, tmp_path: Path) -> None:
        pd = pytest.importorskip("pandas")
        from py123d.parser.av2.av2_sensor_parser import _get_av2_lidar_merged_metadata

        (tmp_path / "calibration").mkdir()
        pose = {"qw": 1.0, "qx": 0.0, "qy": 0.0, "qz": 0.0, "tx_m": 1.0, "ty_m": 0.0, "tz_m": 1.6}
        rows = [{"sensor_name": name, **pose} for name in ("up_lidar", "down_lidar")]
        pd.DataFrame(rows).to_feather(tmp_path / "calibration" / "egovehicle_SE3_sensor.feather")
        metadata = _get_av2_lidar_merged_metadata(tmp_path)
        assert [m.points_posed_at for m in metadata.values()] == [LidarPointsPosedAt.SWEEP_START] * 2
