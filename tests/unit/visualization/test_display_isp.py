"""Tests for the display correction of the viewer."""

import numpy as np
import pytest

from py123d.datatypes import Timestamp
from py123d.datatypes.sensors.base_camera import Camera, CameraID
from py123d.datatypes.sensors.ftheta_camera import FThetaCameraMetadata
from py123d.geometry.pose import PoseSE3
from py123d.visualization.viser.utils.display_isp import apply_display_isp, display_image

_CURVE = [0.0, 0.6, 1.0]
ISP = {
    "storage_gamma": 1.0,
    "black_level": 0.2,
    "white_level": 0.8,
    "ccm": [[1.5, -0.3, -0.2], [-0.2, 1.4, -0.2], [-0.1, -0.4, 1.5]],
    "tone_curve": {"x": [0.0, 0.5, 1.0], "red": _CURVE, "green": _CURVE, "blue": _CURVE},
}
IMAGE = np.random.default_rng(0).integers(0, 256, (8, 12, 3), np.uint8)


def _camera(isp, color_corrected: bool) -> Camera:
    metadata = FThetaCameraMetadata("front", CameraID.FTCAM_F0, None, 12, 8, PoseSE3.identity(), isp=isp)
    return Camera(metadata, IMAGE, PoseSE3.identity(), Timestamp.from_us(0), color_corrected=color_corrected)


def test_stored_image_gets_the_display_correction():
    displayed = display_image(_camera(ISP, color_corrected=False))
    np.testing.assert_array_equal(displayed, apply_display_isp(IMAGE, ISP))
    assert (displayed != IMAGE).any()


@pytest.mark.parametrize(("isp", "color_corrected"), [(ISP, True), (None, False)])
def test_corrected_image_and_image_without_isp_are_shown_as_they_are(isp, color_corrected):
    np.testing.assert_array_equal(display_image(_camera(isp, color_corrected)), IMAGE)
