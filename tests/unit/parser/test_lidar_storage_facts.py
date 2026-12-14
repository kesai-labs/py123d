"""What parsers state in their ``LidarMetadata`` about how they store their sweeps."""

from pathlib import Path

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
