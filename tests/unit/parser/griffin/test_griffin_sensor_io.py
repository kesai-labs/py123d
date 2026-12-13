"""Griffin: the float intensity of the files in [0, 1] is stored as the uint8 intensity, scaled by 255."""

import numpy as np
import pytest

from py123d.datatypes.sensors.lidar import LidarFeature


def test_intensity_is_scaled_to_uint8(tmp_path):
    pytest.importorskip("plyfile")
    from py123d.parser.griffin.griffin_sensor_io import load_griffin_point_cloud_data_from_path

    path = tmp_path / "000000.ply"
    path.write_text(
        "ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\n"
        "property float I\nend_header\n1 0 0 0.3170\n0 1 0 0.9980\n0 0 1 1.0000\n"
    )
    xyz, features = load_griffin_point_cloud_data_from_path(path)
    assert xyz.shape == (3, 3)
    intensity = features[LidarFeature.INTENSITY.serialize()]
    assert intensity.dtype == np.uint8
    assert intensity.tolist() == [81, 254, 255]
