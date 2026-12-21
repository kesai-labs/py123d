"""Tests of the NuReasoning parser."""


class TestGetNureasoningLidarMergedMetadata:
    """The LiDAR metadata of a NuReasoning log."""

    def test_no_lidar_extrinsic_is_published(self) -> None:
        from py123d.parser.nureasoning.nureasoning_parser import _get_nureasoning_lidar_merged_metadata

        metadata = _get_nureasoning_lidar_merged_metadata()
        assert len(metadata) > 0
        assert not any(m.extrinsic_is_known for m in metadata.values())
