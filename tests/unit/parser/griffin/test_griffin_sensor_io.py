"""Griffin lidar loader: the float intensity of the files in [0, 1] is stored as the uint8 intensity, scaled by 255,
and the points of the files (in the lidar frame) are moved to the ego frame with the extrinsic of the lidar."""

import numpy as np
import pytest

from py123d.datatypes.sensors.lidar import LidarFeature, LidarID, LidarMetadata
from py123d.geometry import PoseSE3


def _write_ply(path, rows):
    header = (
        f"ply\nformat ascii 1.0\nelement vertex {len(rows)}\nproperty float x\nproperty float y\nproperty float z\n"
        "property float I\nend_header\n"
    )
    path.write_text(header + "".join(" ".join(str(v) for v in row) + "\n" for row in rows))


def _metadatas(lidar_to_imu_se3: PoseSE3):
    return {
        LidarID.LIDAR_TOP: LidarMetadata(
            lidar_name="lidar_top", lidar_id=LidarID.LIDAR_TOP, lidar_to_imu_se3=lidar_to_imu_se3
        )
    }


def test_intensity_is_scaled_to_uint8(tmp_path):
    pytest.importorskip("plyfile")
    from py123d.parser.griffin.griffin_sensor_io import load_griffin_point_cloud_data_from_path

    path = tmp_path / "000000.ply"
    _write_ply(path, [(1, 0, 0, 0.3170), (0, 1, 0, 0.9980), (0, 0, 1, 1.0000)])
    xyz, features = load_griffin_point_cloud_data_from_path(path, _metadatas(PoseSE3.identity()))
    assert xyz.shape == (3, 3)
    intensity = features[LidarFeature.INTENSITY.serialize()]
    assert intensity.dtype == np.uint8
    assert intensity.tolist() == [81, 254, 255]


def test_points_are_moved_from_the_lidar_to_the_ego_frame(tmp_path):
    pytest.importorskip("plyfile")
    from py123d.parser.griffin.griffin_sensor_io import load_griffin_point_cloud_data_from_path

    # The lidar of the Griffin vehicle sits 0.25 m forward and 1.10 m above the ego origin (calib/lidar_top.json).
    # A ground point seen 1.10 m below the lidar lies on the ego ground plane (z = 0).
    path = tmp_path / "000000.ply"
    _write_ply(path, [(10.0, 2.0, -1.1, 0.5), (0.0, 0.0, 0.0, 0.5)])
    lidar_to_ego = PoseSE3(x=0.25, y=0.0, z=1.1, qw=1.0, qx=0.0, qy=0.0, qz=0.0)
    xyz, _ = load_griffin_point_cloud_data_from_path(path, _metadatas(lidar_to_ego))
    assert xyz.dtype == np.float32
    np.testing.assert_allclose(xyz, [[10.25, 2.0, 0.0], [0.25, 0.0, 1.1]], atol=1e-5)


def test_a_rotated_lidar_is_rotated_into_the_ego_frame(tmp_path):
    pytest.importorskip("plyfile")
    from py123d.parser.griffin.griffin_sensor_io import load_griffin_point_cloud_data_from_path

    # A lidar turned 90 degrees to the left: its x axis is the ego y axis.
    path = tmp_path / "000000.ply"
    _write_ply(path, [(1.0, 0.0, 0.0, 0.5)])
    half = np.sqrt(0.5)
    lidar_to_ego = PoseSE3(x=0.0, y=0.0, z=0.0, qw=half, qx=0.0, qy=0.0, qz=half)
    xyz, _ = load_griffin_point_cloud_data_from_path(path, _metadatas(lidar_to_ego))
    np.testing.assert_allclose(xyz, [[0.0, 1.0, 0.0]], atol=1e-5)
