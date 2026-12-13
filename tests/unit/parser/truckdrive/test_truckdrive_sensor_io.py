"""The TruckDrive loaders: the columns of the joint Aeva cloud and of the Ousters, and their times in microseconds."""

import numpy as np

from py123d.datatypes.sensors.lidar import LidarFeature, LidarMetadata, LidarScanPattern
from py123d.geometry import PoseSE3
from py123d.parser.truckdrive.truckdrive_constants import (
    AEVA_INTENSITY_DB_STEP,
    AEVA_LIDAR_ID,
    AEVA_LIDAR_MODEL,
    AEVA_SENSOR_FRAMES,
    OUSTER_LIDAR_ID_MAPPING,
    OUSTER_LIDAR_MODELS,
)
from py123d.parser.truckdrive.truckdrive_sensor_io import load_truckdrive_point_cloud_data_from_path


def _write_aeva(tmp_path, points: np.ndarray, name: str = "0000_25086464.bin"):
    folder = tmp_path / "scene_1_1" / "lidar" / "aeva" / "joint_lidars" / "points"
    folder.mkdir(parents=True)
    path = folder / name
    points.astype(np.float64).tofile(path)
    return path


def _aeva_points() -> np.ndarray:
    points = np.zeros((3, 11), dtype=np.float64)
    points[:, :3] = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
    points[:, 3] = [0.5, -2.25, 15.0]  # The radial velocity in m/s.
    points[:, 4] = np.array([-244, -200, -50]) * AEVA_INTENSITY_DB_STEP  # The intensity in dB.
    points[:, 5] = [0.23, 127.0, 203436.0]  # The reflectivity.
    points[:, 6] = [1167360, 2148, 99701440]  # The time offset in ns.
    points[:, 7] = [1, 6, 7]  # The sensor.
    direction = points[:, :3] / np.linalg.norm(points[:, :3], axis=1, keepdims=True)
    points[:, 8:11] = points[:, 3:4] * direction  # The velocity vector.
    return points


def test_aeva_columns(tmp_path):
    points = _aeva_points()
    path = _write_aeva(tmp_path, points)
    metadata = {AEVA_LIDAR_ID: LidarMetadata("aeva_joint_lidars", AEVA_LIDAR_ID, PoseSE3.identity())}
    xyz, features = load_truckdrive_point_cloud_data_from_path(path, metadata)
    np.testing.assert_allclose(xyz, points[:, :3])
    assert features[LidarFeature.IDS.serialize()].tolist() == [int(AEVA_LIDAR_ID)] * 3
    assert features[LidarFeature.SENSOR.serialize()].tolist() == [1, 6, 7]
    assert features[LidarFeature.SENSOR.serialize()].dtype == np.uint8
    # The radial velocity and the reflectivity are kept as they are.
    np.testing.assert_array_equal(features[LidarFeature.RADIAL_VELOCITY.serialize()], points[:, 3].astype(np.float32))
    np.testing.assert_array_equal(features[LidarFeature.REFLECTIVITY.serialize()], points[:, 5].astype(np.float32))
    # The intensity is the dB on the grid of the files, shifted into uint8: 255 + dB / step.
    intensity = features[LidarFeature.INTENSITY.serialize()]
    assert intensity.dtype == np.uint8
    assert intensity.tolist() == [11, 55, 205]
    np.testing.assert_allclose((intensity.astype(np.float64) - 255) * AEVA_INTENSITY_DB_STEP, points[:, 4], atol=1e-9)
    # The time: the file time (25086464 ns) plus the offset, in microseconds.
    assert features[LidarFeature.TIMESTAMPS.serialize()].tolist() == [26253, 25088, 124787]


def test_aeva_intensity_keeps_every_value(tmp_path):
    points = np.zeros((195, 11), dtype=np.float64)
    points[:, :3] = 1.0
    points[:, 4] = -np.arange(50, 245) * AEVA_INTENSITY_DB_STEP + 1e-4  # Within 1e-4 dB of the grid, as in the data.
    points[:, 7] = 1
    path = _write_aeva(tmp_path, points)
    metadata = {AEVA_LIDAR_ID: LidarMetadata("aeva_joint_lidars", AEVA_LIDAR_ID, PoseSE3.identity())}
    _, features = load_truckdrive_point_cloud_data_from_path(path, metadata)
    intensity = features[LidarFeature.INTENSITY.serialize()]
    assert len(np.unique(intensity)) == 195
    assert np.all(np.diff(intensity.astype(int)) < 0)  # Ordered as the dB.


def test_ouster_columns(tmp_path):
    folder = tmp_path / "scene_1_1" / "lidar" / "ouster" / "sideward_left" / "points"
    folder.mkdir(parents=True)
    points = np.zeros((3, 7), dtype=np.float32)
    points[:, :3] = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
    points[:, 3] = [4, 700, 5740]  # The signal (photons), dropped.
    points[:, 4] = [0, 256, 51510784]  # The time offset in ns.
    points[:, 5] = [1, 128, 255]  # The reflectivity, kept as the intensity.
    points[:, 6] = [0, 64, 127]  # The ring.
    path = folder / "0001_95731968.bin"
    points.tofile(path)
    lidar_id = OUSTER_LIDAR_ID_MAPPING["sideward_left"]
    metadata = {lidar_id: LidarMetadata("sideward_left", lidar_id, PoseSE3.identity())}
    _, features = load_truckdrive_point_cloud_data_from_path(path, metadata)
    assert features[LidarFeature.INTENSITY.serialize()].tolist() == [1, 128, 255]
    assert features[LidarFeature.CHANNEL.serialize()].tolist() == [0, 64, 127]
    assert features[LidarFeature.TIMESTAMPS.serialize()].tolist() == [95731, 95732, 147242]


def test_lidar_models_and_sensor_frames():
    assert AEVA_LIDAR_MODEL.scan_pattern == LidarScanPattern.RASTER
    assert AEVA_LIDAR_MODEL.num_lasers is None
    assert set(OUSTER_LIDAR_MODELS) == set(OUSTER_LIDAR_ID_MAPPING)
    for model in OUSTER_LIDAR_MODELS.values():
        assert model.scan_pattern == LidarScanPattern.SPINNING and model.num_lasers == 128
    assert set(AEVA_SENSOR_FRAMES) == {1, 2, 3, 6, 7}
