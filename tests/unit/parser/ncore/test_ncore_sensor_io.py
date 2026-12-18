"""The NCore lidar loader keeps the beam and column index of every ray (``model_element``) as CHANNEL and COLUMN."""

import numpy as np

from py123d.datatypes.sensors.lidar import LidarFeature, LidarID, LidarMetadata
from py123d.geometry import PoseSE3
from py123d.parser.ncore import ncore_sensor_io


class _FakeLidarReader:
    """The calls of the NCore V4 lidar reader that the loader makes, on three rays (the second without a return)."""

    def __init__(self, with_element: bool):
        self._rays = {
            "direction": np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32),
            "timestamp_us": np.array([10, 20, 30], dtype=np.int64),
        }
        if with_element:
            self._rays["model_element"] = np.array([[3, 100], [4, 101], [127, 3598]], dtype=np.uint16)

    def has_frame_ray_bundle_data(self, ts, name):
        return name in self._rays

    def get_frame_ray_bundle_data(self, ts, name):
        return self._rays[name]

    def get_frame_ray_bundle_return_data(self, ts, name, return_index=0):
        return {
            "distance_m": np.array([2.0, 0.0, 5.0], dtype=np.float32),
            "intensity": np.array([0.5, 0.0, 1.0], dtype=np.float32),
        }[name]

    def get_frame_ray_bundle_return_valid_mask(self, ts):
        return np.array([[True, False, True]])


def _load(monkeypatch, with_element: bool):
    monkeypatch.setattr(ncore_sensor_io, "_open_lidar_reader", lambda path: (None, _FakeLidarReader(with_element)))
    metadata = {LidarID.LIDAR_TOP: LidarMetadata("lidar_top_360fov", LidarID.LIDAR_TOP, PoseSE3.identity())}
    return ncore_sensor_io.load_ncore_point_cloud_data_from_path("clip.zarr.itar", 0, metadata)


def test_beam_and_column_are_kept(monkeypatch):
    xyz, features = _load(monkeypatch, with_element=True)
    np.testing.assert_allclose(xyz, [[2, 0, 0], [0, 0, 5]])
    assert features[LidarFeature.CHANNEL.serialize()].tolist() == [3, 127]
    assert features[LidarFeature.CHANNEL.serialize()].dtype == np.uint8
    assert features[LidarFeature.COLUMN.serialize()].tolist() == [100, 3598]
    assert features[LidarFeature.COLUMN.serialize()].dtype == np.uint16
    assert features[LidarFeature.TIMESTAMPS.serialize()].tolist() == [10, 30]


def test_frames_without_model_element(monkeypatch):
    _, features = _load(monkeypatch, with_element=False)
    assert LidarFeature.CHANNEL.serialize() not in features
    assert LidarFeature.COLUMN.serialize() not in features
