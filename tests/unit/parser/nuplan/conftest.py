from typing import Any, Callable, Tuple

import pytest


@pytest.fixture
def sweep_times() -> Callable[[Any], Tuple[int, int]]:
    """The start and end time stamp (µs) of a sweep the nuPlan parsers yield, whichever type it has."""

    def times(lidar: Any) -> Tuple[int, int]:
        end = lidar.end_timestamp if hasattr(lidar, "end_timestamp") else lidar.timestamp_end
        start = lidar.start_timestamp if hasattr(lidar, "start_timestamp") else lidar.timestamp
        return start.time_us, end.time_us

    return times
