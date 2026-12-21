"""The number of lasers of a :class:`LidarModel`, the sensor poses of a joined stream and the new point features."""

import numpy as np
import pytest

from py123d.datatypes.sensors.lidar import (
    LIDAR_FEATURE_DTYPES,
    Lidar,
    LidarFeature,
    LidarID,
    LidarMetadata,
    LidarModel,
    LidarScanPattern,
)
from py123d.datatypes.time.timestamp import Timestamp
from py123d.geometry import PoseSE3


def test_num_lasers_defaults_to_the_elevations():
    model = LidarModel("x", LidarScanPattern.SPINNING, laser_elevations=[0.1, 0.0, -0.1])
    assert model.num_lasers == 3


def test_num_lasers_without_elevations():
    model = LidarModel("x", LidarScanPattern.SPINNING, num_lasers=128)
    assert model.num_lasers == 128
    assert model.laser_elevations is None
    assert LidarModel("y", LidarScanPattern.RASTER).num_lasers is None


def test_num_lasers_must_match_the_elevations():
    with pytest.raises(ValueError):
        LidarModel("x", LidarScanPattern.SPINNING, laser_elevations=[0.1, 0.0], num_lasers=3)


def test_num_lasers_roundtrip():
    model = LidarModel.from_dict(LidarModel("x", LidarScanPattern.SPINNING, num_lasers=40).to_dict())
    assert model.num_lasers == 40
    assert model.scan_pattern == LidarScanPattern.SPINNING
    # Metadata written before num_lasers existed has no such key.
    old = {"model_name": "x", "scan_pattern": int(LidarScanPattern.SPINNING), "laser_elevations": [0.0, 0.1]}
    assert LidarModel.from_dict(old).num_lasers == 2


def test_sensor_poses_roundtrip():
    poses = {
        1: PoseSE3.from_list([1.0, 0.2, 2.0, 1.0, 0.0, 0.0, 0.0]),
        7: PoseSE3.from_list([3.0, 0.0, 2.5, 0.0, 0.0, 0.0, 1.0]),
    }
    metadata = LidarMetadata("aeva", LidarID.LIDAR_FRONT, PoseSE3.identity(), sensors_to_imu_se3=poses)
    data = metadata.to_dict()
    assert sorted(data["sensors_to_imu_se3"]) == ["1", "7"]
    restored = LidarMetadata.from_dict(data)
    assert sorted(restored.sensors_to_imu_se3) == [1, 7]
    for key, pose in poses.items():
        np.testing.assert_allclose(restored.sensors_to_imu_se3[key].tolist(), pose.tolist())


def test_sensor_poses_not_written_when_unset():
    metadata = LidarMetadata("top", LidarID.LIDAR_TOP, PoseSE3.identity())
    assert "sensors_to_imu_se3" not in metadata.to_dict()
    assert LidarMetadata.from_dict(metadata.to_dict()).sensors_to_imu_se3 is None


def test_new_features_and_properties():
    assert LIDAR_FEATURE_DTYPES[LidarFeature.RADIAL_VELOCITY] == np.float32
    assert LIDAR_FEATURE_DTYPES[LidarFeature.REFLECTIVITY] == np.float32
    assert LIDAR_FEATURE_DTYPES[LidarFeature.RETURN_INDEX] == np.uint8
    features = {
        LidarFeature.COLUMN.serialize(): np.array([0, 3599]),
        LidarFeature.SENSOR.serialize(): np.array([1, 7]),
        LidarFeature.RADIAL_VELOCITY.serialize(): np.array([-12.5, 3.0]),
        LidarFeature.REFLECTIVITY.serialize(): np.array([0.2, 2e5]),
        LidarFeature.RETURN_INDEX.serialize(): np.array([0, 1]),
    }
    lidar = Lidar(
        timestamp=Timestamp.from_s(0.0),
        timestamp_end=Timestamp.from_s(0.1),
        metadata=LidarMetadata("x", LidarID.LIDAR_TOP, PoseSE3.identity()),
        point_cloud_3d=np.zeros((2, 3), dtype=np.float32),
        point_cloud_features=features,
    )
    assert lidar.column.dtype == np.uint16 and lidar.column.tolist() == [0, 3599]
    assert lidar.sensor.dtype == np.uint8 and lidar.sensor.tolist() == [1, 7]
    assert lidar.radial_velocity.dtype == np.float32 and lidar.radial_velocity.tolist() == [-12.5, 3.0]
    assert lidar.reflectivity.dtype == np.float32
    assert lidar.return_index.dtype == np.uint8 and lidar.return_index.tolist() == [0, 1]
    empty = Lidar(
        timestamp=Timestamp.from_s(0.0),
        timestamp_end=Timestamp.from_s(0.1),
        metadata=LidarMetadata("x", LidarID.LIDAR_TOP, PoseSE3.identity()),
        point_cloud_3d=np.zeros((2, 3), dtype=np.float32),
    )
    assert empty.radial_velocity is None and empty.return_index is None
