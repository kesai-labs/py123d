"""Tests of the nuScenes extraction utilities."""

from typing import Any, Dict

import pytest

from py123d.datatypes.sensors.lidar import LidarID, LidarPointsPosedAt


class TestGetNuscenesLidarMergedMetadata:
    """The LiDAR metadata of a nuScenes scene."""

    def test_sweeps_are_in_the_pose_at_their_end(self) -> None:
        pytest.importorskip("nuscenes")
        from py123d.parser.nuscenes.utils.nuscenes_extraction import get_nuscenes_lidar_merged_metadata

        class Nusc:
            records = {
                "sample": {"data": {"LIDAR_TOP": "sweep"}},
                "sample_data": {"calibrated_sensor_token": "calibration"},
                "calibrated_sensor": {"rotation": [1.0, 0.0, 0.0, 0.0], "translation": [0.9, 0.0, 1.8]},
            }

            def get(self, table: str, token: str) -> Dict[str, Any]:
                return self.records[table]

        metadata = get_nuscenes_lidar_merged_metadata(Nusc(), {"first_sample_token": "sample"})
        assert metadata[LidarID.LIDAR_TOP].points_posed_at is LidarPointsPosedAt.SWEEP_END
