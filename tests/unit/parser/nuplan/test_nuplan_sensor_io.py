"""Tests of the nuPlan sensor I/O."""

from py123d.parser.nuplan.nuplan_sensor_io import nuplan_sweep_times


class TestNuplanSweepTimes:
    """The start and end of a nuPlan sweep."""

    def test_a_sweep_ends_at_its_time_stamp(self) -> None:
        start, end = nuplan_sweep_times(1_000_000)
        assert (start.time_us, end.time_us) == (950_000, 1_000_000)
