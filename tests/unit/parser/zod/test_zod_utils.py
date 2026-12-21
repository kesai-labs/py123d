"""Tests of the ZOD utilities."""

import numpy as np

from py123d.datatypes.sensors.lidar import LidarID


class TestZodLidarMergedMetadata:
    """The LiDAR metadata of a ZOD log."""

    def test_only_the_extrinsic_of_the_roof_lidar_is_known(self) -> None:
        from py123d.parser.zod.utils.zod_utils import zod_lidar_merged_metadata

        metadata = zod_lidar_merged_metadata(np.eye(4))
        assert {i: m.extrinsic_is_known for i, m in metadata.items()} == {
            LidarID.LIDAR_TOP: True,
            LidarID.LIDAR_SIDE_RIGHT: False,
            LidarID.LIDAR_SIDE_LEFT: False,
        }
