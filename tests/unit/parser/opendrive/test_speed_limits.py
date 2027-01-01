from io import BytesIO
from typing import List, Optional

import pytest

from py123d.datatypes.map_objects import Lane
from py123d.parser.opendrive.opendrive_map_parser import iter_xodr_map_objects

ROAD = """
<road name="" length="100.0" id="{road_id}" junction="-1">
    <link>{link}</link>
    <type s="0.0" type="motorway">{speed}</type>
    <planView><geometry s="0.0" x="{x}" y="0.0" hdg="0.0" length="100.0"><line/></geometry></planView>
    <elevationProfile><elevation s="0.0" a="0.0" b="0.0" c="0.0" d="0.0"/></elevationProfile>
    <lanes>
        <laneOffset s="0.0" a="0.0" b="0.0" c="0.0" d="0.0"/>
        <laneSection s="0.0">
            <center><lane id="0" type="none" level="false"/></center>
            <right>
                <lane id="-1" type="driving" level="false"><width sOffset="0.0" a="3.5" b="0.0" c="0.0" d="0.0"/></lane>
            </right>
        </laneSection>
    </lanes>
</road>
"""
PREDECESSOR = '<predecessor elementType="road" elementId="{}" contactPoint="end"/>'
SUCCESSOR = '<successor elementType="road" elementId="{}" contactPoint="start"/>'


def _speed_limits(speed: str) -> List[Optional[float]]:
    """Speed limits of the lanes converted from a three-road map whose middle road has the given speed element."""
    roads = [
        ROAD.format(road_id=1, x=0.0, link=SUCCESSOR.format(2), speed=""),
        ROAD.format(road_id=2, x=100.0, link=PREDECESSOR.format(1) + SUCCESSOR.format(3), speed=speed),
        ROAD.format(road_id=3, x=200.0, link=PREDECESSOR.format(2), speed=""),
    ]
    xodr_file = BytesIO(f"<OpenDRIVE>{''.join(roads)}</OpenDRIVE>".encode())
    # The outer roads have a link on one side only, so the parser skips them
    return [obj.speed_limit_mps for obj in iter_xodr_map_objects(xodr_file) if isinstance(obj, Lane)]


@pytest.mark.parametrize(
    "speed, expected_mps",
    [
        ('<speed max="10" unit="m/s"/>', 10.0),
        ('<speed max="10"/>', 10.0),  # m/s is the default unit
        ('<speed max="36" unit="km/h"/>', 10.0),
        ('<speed max="10" unit="mph"/>', 4.4704),
    ],
)
def test_road_speed_is_converted_to_mps(speed: str, expected_mps: float):
    assert _speed_limits(speed) == [pytest.approx(expected_mps)]


@pytest.mark.parametrize("speed", ['<speed max="no limit"/>', '<speed max="undefined" unit="km/h"/>', ""])
def test_road_without_numeric_speed_keeps_its_lanes(speed: str):
    assert _speed_limits(speed) == [None]
