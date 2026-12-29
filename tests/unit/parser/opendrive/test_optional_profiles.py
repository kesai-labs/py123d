import io

import numpy as np
import pytest

from py123d.datatypes import Lane
from py123d.parser.opendrive.opendrive_map_parser import iter_xodr_map_objects

ZERO = 's="0" a="0" b="0" c="0" d="0"'
LANE_OFFSET = f"<laneOffset {ZERO}/>"
ELEVATION_PROFILE = f"<elevationProfile><elevation {ZERO}/></elevationProfile>"


def _parse_lanes(lane_offset: str, elevation_profile: str) -> list[Lane]:
    """Lanes of a map with one straight road of 10m, with one 3m wide lane per direction."""
    lane = '<lane id="{}" type="driving" level="false"><width sOffset="0" a="3" b="0" c="0" d="0"/></lane>'
    xodr = f"""
    <OpenDRIVE>
      <header revMajor="1" revMinor="4"/>
      <road id="1" junction="-1" length="10">
        <link>
          <predecessor elementType="road" elementId="1" contactPoint="end"/>
          <successor elementType="road" elementId="1" contactPoint="start"/>
        </link>
        <planView><geometry s="0" x="0" y="0" hdg="0" length="10"><line/></geometry></planView>
        {elevation_profile}
        <lanes>
          {lane_offset}
          <laneSection s="0">
            <left>{lane.format(1)}</left>
            <center><lane id="0" type="none" level="false"/></center>
            <right>{lane.format(-1)}</right>
          </laneSection>
        </lanes>
      </road>
    </OpenDRIVE>
    """
    return [obj for obj in iter_xodr_map_objects(io.BytesIO(xodr.encode())) if isinstance(obj, Lane)]


class TestOptionalProfiles:
    """laneOffset, elevationProfile and elevation are optional in OpenDRIVE."""

    @pytest.mark.parametrize("lane_offset", [LANE_OFFSET, ""])
    @pytest.mark.parametrize("elevation_profile", [ELEVATION_PROFILE, "<elevationProfile/>", ""])
    def test_omitted_profiles_are_zero(self, lane_offset: str, elevation_profile: str):
        lanes = {lane.object_id: lane.centerline.array for lane in _parse_lanes(lane_offset, elevation_profile)}

        assert len(lanes) == 2
        np.testing.assert_allclose(lanes["1_0_right_-1"][[0, -1]], [[0, -1.5, 0], [10, -1.5, 0]], atol=1e-9)
        np.testing.assert_allclose(lanes["1_0_left_1"][[0, -1]], [[10, 1.5, 0], [0, 1.5, 0]], atol=1e-9)
