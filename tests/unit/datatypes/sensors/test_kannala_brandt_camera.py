import cv2
import numpy as np
import pytest

from py123d.datatypes.metadata.base_metadata import BaseMetadata
from py123d.datatypes.sensors.base_camera import CameraID, CameraModel, camera_metadata_from_dict
from py123d.datatypes.sensors.kannala_brandt_camera import (
    KannalaBrandtCameraMetadata,
    KannalaBrandtDistortion,
    KannalaBrandtDistortionIndex,
)
from py123d.datatypes.sensors.pinhole_camera import PinholeIntrinsics
from py123d.geometry import PoseSE3

# The front camera of ZOD frame 009158 (calibration.json, camera_type "kannala"): 3848x2168, about 120 x 67 degrees.
ZOD_FX, ZOD_CX, ZOD_CY = 1857.34965296426, 1917.924623722001, 1115.149284613926
ZOD_DISTORTION = [-0.005929819386850717, -0.05365762817412967, 0.06591502408612318, -0.02476903349497533]


def _zod_camera() -> KannalaBrandtCameraMetadata:
    return KannalaBrandtCameraMetadata(
        camera_name="front",
        camera_id=CameraID.KBCAM_F0,
        intrinsics=PinholeIntrinsics(fx=ZOD_FX, fy=ZOD_FX, cx=ZOD_CX, cy=ZOD_CY),
        distortion=KannalaBrandtDistortion(*ZOD_DISTORTION),
        width=3848,
        height=2168,
        camera_to_imu_se3=PoseSE3(2.0, 0.0, 1.1, 0.5, -0.5, 0.5, -0.5),
    )


def _rays(num: int = 500, max_angle_deg: float = 75.0) -> np.ndarray:
    rng = np.random.default_rng(0)
    theta = np.deg2rad(rng.uniform(0.0, max_angle_deg, num))
    phi = rng.uniform(-np.pi, np.pi, num)
    distance = rng.uniform(1.0, 200.0, num)
    return (
        np.column_stack([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)]) * distance[:, None]
    )


def test_the_distortion_coefficients_are_indexed():
    distortion = KannalaBrandtDistortion(0.1, 0.2, 0.3, 0.4)
    assert [distortion.k1, distortion.k2, distortion.k3, distortion.k4] == [0.1, 0.2, 0.3, 0.4]
    assert distortion.array[KannalaBrandtDistortionIndex.K3] == 0.3
    assert KannalaBrandtDistortion.from_array(np.array([1.0, 2.0, 3.0, 4.0])).k4 == 4.0


def test_the_projection_equals_opencv_fisheye():
    camera = _zod_camera()
    points = _rays()
    pixels, in_fov, depth = camera.project_to_image(points)

    camera_matrix = np.array([[ZOD_FX, 0.0, ZOD_CX], [0.0, ZOD_FX, ZOD_CY], [0.0, 0.0, 1.0]])
    expected, _ = cv2.fisheye.projectPoints(
        points.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), camera_matrix, np.array(ZOD_DISTORTION)
    )
    assert pixels == pytest.approx(expected.reshape(-1, 2), abs=1e-6)
    assert depth == pytest.approx(points[:, 2])
    assert np.array_equal(
        in_fov, (pixels[:, 0] >= 0) & (pixels[:, 0] < 3848) & (pixels[:, 1] >= 0) & (pixels[:, 1] < 2168)
    )


def test_the_projection_equals_the_zod_devkit_formula():
    """zod/utils/geometry.py project_3d_to_2d_kannala: theta = arctan2(|xy|, z), theta_d = theta (1 + k1 theta^2 + ...),
    u = fx theta_d x / |xy| + cx."""
    camera = _zod_camera()
    points = _rays()
    norm = np.linalg.norm(points[:, :2], axis=1)
    theta = np.arctan2(norm, points[:, 2])
    k1, k2, k3, k4 = ZOD_DISTORTION
    theta_d = theta * (1 + k1 * theta**2 + k2 * theta**4 + k3 * theta**6 + k4 * theta**8)
    expected = np.column_stack(
        [ZOD_FX * theta_d * points[:, 0] / norm + ZOD_CX, ZOD_FX * theta_d * points[:, 1] / norm + ZOD_CY]
    )
    assert camera.project_to_image(points)[0] == pytest.approx(expected, abs=1e-6)


def test_points_on_the_axis_and_behind_the_camera():
    camera = _zod_camera()
    pixels, in_fov, depth = camera.project_to_image(np.array([[0.0, 0.0, 5.0], [0.0, 0.0, -5.0], [1.0, 0.0, 0.0]]))
    assert pixels[0] == pytest.approx([ZOD_CX, ZOD_CY])
    assert in_fov.tolist() == [True, False, False]  # z <= 0 is outside the field of view
    assert np.all(np.isfinite(pixels))


def test_a_point_beyond_the_peak_of_the_distortion_is_outside_the_field_of_view():
    """With these coefficients theta_d rises to 1.278 at 81.1 degrees and falls back to 1.148 at 90 degrees. A lidar
    point of a ZOD drive 2.56 m left of and 1.34 m below the camera, 1 cm ahead of it (89.8 degrees off the axis),
    is imaged at about (22, 2106) px, in the lower left corner of the image, where the image shows rays about 70
    degrees off the axis."""
    camera = _zod_camera()
    pixels, in_fov, _ = camera.project_to_image(np.array([[-2.56, 1.34, 0.01]]))
    assert 0 <= pixels[0, 0] < 3848 and 0 <= pixels[0, 1] < 2168
    assert not in_fov[0]


def test_the_field_of_view_matches_the_zod_calibration():
    camera = _zod_camera()
    # calibration.json of 009158: "field_of_view": [121.16, 67.29]
    assert np.rad2deg(camera.fov_x) == pytest.approx(121.16, abs=0.5)
    assert np.rad2deg(camera.fov_y) == pytest.approx(67.29, abs=0.5)


def test_the_metadata_roundtrips_through_a_dictionary():
    camera = _zod_camera()
    data = camera.to_dict()
    assert data["camera_model"] == CameraModel.KANNALA_BRANDT.serialize()
    restored = camera_metadata_from_dict(data)
    assert isinstance(restored, KannalaBrandtCameraMetadata) and isinstance(restored, BaseMetadata)
    assert restored.to_dict() == data
    assert restored.camera_id == CameraID.KBCAM_F0
    assert restored.intrinsics.array == pytest.approx(camera.intrinsics.array)
    assert restored.distortion.array == pytest.approx(camera.distortion.array)
    empty = KannalaBrandtCameraMetadata("front", CameraID.KBCAM_F0, None, None, 10, 10, PoseSE3.identity())
    assert KannalaBrandtCameraMetadata.from_dict(empty.to_dict()).intrinsics is None
    with pytest.raises(ValueError):
        empty.project_to_image(np.ones((1, 3)))


def test_a_camera_without_distortion_is_equidistant():
    camera = KannalaBrandtCameraMetadata(
        "front", CameraID.KBCAM_F0, PinholeIntrinsics(fx=100.0, fy=100.0, cx=50.0, cy=50.0), None, 100, 100,
        PoseSE3.identity(),
    )  # fmt: skip
    pixels, _, _ = camera.project_to_image(np.array([[1.0, 0.0, 1.0]]))
    assert pixels[0] == pytest.approx([50.0 + 100.0 * np.pi / 4, 50.0])
