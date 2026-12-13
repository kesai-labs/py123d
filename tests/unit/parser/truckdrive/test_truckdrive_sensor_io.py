"""The TruckDrive loader keeps the sensor of every point of the joint Aeva cloud (column 7) as the feature SENSOR."""

import numpy as np

from py123d.datatypes.sensors.lidar import LidarFeature, LidarMetadata
from py123d.geometry import PoseSE3
from py123d.parser.truckdrive.truckdrive_constants import AEVA_LIDAR_ID
from py123d.parser.truckdrive.truckdrive_sensor_io import load_truckdrive_point_cloud_data_from_path


def test_aeva_sensor_is_kept(tmp_path):
    folder = tmp_path / "scene_1_1" / "lidar" / "aeva" / "joint_lidars" / "points"
    folder.mkdir(parents=True)
    points = np.zeros((3, 11), dtype=np.float64)
    points[:, :3] = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
    points[:, 3] = [0.5, 2.0, 300.0]   # Clipped to 0..255 as intensity.
    points[:, 6] = [100, 2148, 4196]   # The time.
    points[:, 7] = [1, 6, 7]           # The sensor.
    path = folder / "0000_100.bin"
    points.tofile(path)
    metadata = {AEVA_LIDAR_ID: LidarMetadata("aeva_joint_lidars", AEVA_LIDAR_ID, PoseSE3.identity())}
    xyz, features = load_truckdrive_point_cloud_data_from_path(path, metadata)
    np.testing.assert_allclose(xyz, points[:, :3])
    assert features[LidarFeature.SENSOR.serialize()].tolist() == [1, 6, 7]
    assert features[LidarFeature.SENSOR.serialize()].dtype == np.uint8
    assert features[LidarFeature.TIMESTAMPS.serialize()].tolist() == [100, 2148, 4196]
    assert features[LidarFeature.IDS.serialize()].tolist() == [int(AEVA_LIDAR_ID)] * 3
