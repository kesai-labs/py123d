"""Tests of the 123D -> NCore exporter's geometry and label conversion (the NCore writer itself needs a real log)."""

import numpy as np
import pytest

pytest.importorskip("ncore", reason="the NCore exporter needs the 'ncore' extra")

from ncore.data import LabelSource  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

from py123d.datatypes.sensors.base_camera import CameraID  # noqa: E402
from py123d.datatypes.sensors.ftheta_camera import FThetaCameraMetadata, FThetaIntrinsics  # noqa: E402
from py123d.exporter.ncore.ncore_exporter import (  # noqa: E402
    NUREC_CLASS_NAMES,
    NCoreExportConfig,
    cuboid_observation,
    level_world,
    lidar_sensor_frame,
    scaled_ftheta_parameters,
)
from py123d.geometry import PoseSE3  # noqa: E402


def _pose(yaw: float, pitch: float, roll: float, translation) -> np.ndarray:
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("ZYX", [yaw, pitch, roll]).as_matrix()
    pose[:3, 3] = translation
    return pose


def test_level_world_keeps_position_and_yaw_and_drops_pitch_and_roll():
    world = level_world(_pose(0.7, 0.05, -0.03, [10.0, 20.0, 3.0]))
    assert world[:3, 3] == pytest.approx([10.0, 20.0, 3.0])
    assert world[:3, 2] == pytest.approx([0.0, 0.0, 1.0])
    assert np.arctan2(world[1, 0], world[0, 0]) == pytest.approx(0.7)


def test_a_spinning_lidar_keeps_its_frame():
    lidar_to_rig = _pose(0.0124 * 2, -0.0076, 0.0, [1.126, 0.0, 1.897])
    assert lidar_sensor_frame(lidar_to_rig) == pytest.approx(lidar_to_rig)


def test_a_forward_looking_lidar_gets_x_along_its_boresight_and_z_up():
    lidar_to_rig = np.eye(4)
    lidar_to_rig[:3, :3] = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])  # sensor z = rig x (forward)
    lidar_to_rig[:3, 3] = [3.6, 0.0, 0.6]
    frame = lidar_sensor_frame(lidar_to_rig)
    assert frame[:3, 0] == pytest.approx([1.0, 0.0, 0.0]) and frame[:3, 2] == pytest.approx([0.0, 0.0, 1.0])
    assert frame[:3, 3] == pytest.approx([3.6, 0.0, 0.6])
    assert np.linalg.det(frame[:3, :3]) == pytest.approx(1.0)


def _camera(width: int = 3840, height: int = 2160) -> FThetaCameraMetadata:
    forward = [0.0, 1900.0, 0.0, 0.0, 0.0, 0.0]  # pixel radius = 1900 * angle
    backward = [0.0, 1 / 1900.0, 0.0, 0.0, 0.0, 0.0]
    intrinsics = FThetaIntrinsics.from_array(np.array([1919.5, 1079.5, *forward, *backward]))
    return FThetaCameraMetadata(
        camera_name="camera_f",
        camera_id=CameraID.FTCAM_F0,
        intrinsics=intrinsics,
        width=width,
        height=height,
        camera_to_imu_se3=PoseSE3.identity(),
    )


def test_scaled_ftheta_parameters_scale_the_image_and_keep_the_angles():
    parameters = scaled_ftheta_parameters(_camera(), 0.5)
    assert parameters.resolution.tolist() == [1920, 1080]
    assert parameters.principal_point == pytest.approx([959.5, 539.5])  # the image centre stays the image centre
    assert parameters.angle_to_pixeldist_poly[1] == pytest.approx(950.0)
    assert parameters.pixeldist_to_angle_poly[1] == pytest.approx(1 / 950.0)
    corner_radius = np.hypot(960.0, 540.0)
    assert parameters.max_angle == pytest.approx(corner_radius / 950.0, rel=1e-5)


def test_full_scale_keeps_the_intrinsics():
    parameters = scaled_ftheta_parameters(_camera(), 1.0)
    assert parameters.resolution.tolist() == [3840, 2160] and parameters.principal_point == pytest.approx(
        [1919.5, 1079.5]
    )


def test_a_box_is_placed_in_the_levelled_world_with_its_class_renamed():
    world_to_global = _pose(np.pi / 2, 0.0, 0.0, [100.0, 50.0, 2.0])  # the world's x axis points along global y
    box = np.array(
        [100.0, 60.0, 3.0, np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4), 4.5, 1.9, 1.6]
    )  # heading: global y
    observation = cuboid_observation("track_7", "CAR", box, 1_000, np.linalg.inv(world_to_global), NCoreExportConfig())
    assert observation.bbox3.centroid == pytest.approx((10.0, 0.0, 1.0))
    assert observation.bbox3.rot == pytest.approx((0.0, 0.0, 0.0), abs=1e-9)
    assert observation.bbox3.dim == pytest.approx((4.5, 1.9, 1.6))
    assert (observation.track_id, observation.class_id, observation.timestamp_us) == ("track_7", "automobile", 1_000)
    assert observation.source == LabelSource.AUTOLABEL and observation.reference_frame_id == "world"


def test_an_unmapped_class_keeps_its_lower_case_name():
    box = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
    observation = cuboid_observation("t", "TRAFFIC_CONE", box, 0, np.eye(4), NCoreExportConfig())
    assert observation.class_id == "traffic_cone"


def test_moving_classes_get_the_names_of_nurec_s_layers():
    # NuRec keeps a track only if its class name is in a dynamic layer's label_classes (26.11:
    # configs/model/gaussians/composite/dynamic_gaussians_road.yaml)
    assert NUREC_CLASS_NAMES == {
        "car": "automobile",
        "van": "automobile",
        "truck": "heavy_truck",
        "bus": "bus",
        "trailer": "trailer",
        "construction_vehicle": "Other Vehicle - Construction Vehicle",
        "emergency_vehicle": "Emergency Vehicle",
        "train": "train_or_tram_car",
        "motorcycle": "motorcycle",
        "bicycle": "bicycle",
        "scooter": "Personal mobility device",
        "pedestrian": "pedestrian",
        "traffic_officer": "pedestrian",
    }
