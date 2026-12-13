"""The Waymo loader keeps the range image row and column of every point as CHANNEL and COLUMN."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("tensorflow")


def _range_image(ranges: np.ndarray):
    """A range image with the range in channel 0 and a second channel (the intensity)."""
    values = np.stack([ranges, np.ones_like(ranges)], axis=-1).astype(np.float32)
    return SimpleNamespace(data=values.reshape(-1).tolist(), shape=SimpleNamespace(dims=list(values.shape)))


def test_range_image_pixels_follow_the_devkit_order():
    from py123d.datatypes.sensors.lidar import LidarID
    from py123d.parser.wod.wod_perception_sensor_io import _range_image_pixels_of_points

    # The calibrations come unsorted; the devkit iterates them sorted by name (TOP = 1, FRONT = 2).
    frame = SimpleNamespace(context=SimpleNamespace(laser_calibrations=[SimpleNamespace(name=2),
                                                                        SimpleNamespace(name=1)]))
    top = np.array([[0.0, 5.0, 0.0], [7.0, 0.0, 8.0]])
    front = np.array([[0.0, 0.0], [0.0, 3.0]])
    range_images = {1: [_range_image(top)], 2: [_range_image(front)]}
    lidar_ids, rows, columns = _range_image_pixels_of_points(frame, range_images)
    assert lidar_ids.tolist() == [int(LidarID.LIDAR_TOP)] * 3 + [int(LidarID.LIDAR_FRONT)]
    assert rows.tolist() == [0, 1, 1, 1]
    assert columns.tolist() == [1, 0, 2, 1]
    assert rows.dtype == np.uint8 and columns.dtype == np.uint16
