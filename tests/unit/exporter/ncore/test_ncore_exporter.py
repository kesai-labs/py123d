"""Tests of the 123D -> NCore exporter: its geometry and label conversion, which boxes it writes, its options, and
synthetic logs exported and read back with NCore's own readers."""

import logging
from dataclasses import fields
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pyarrow as pa
import pytest

pytest.importorskip("ncore", reason="the NCore exporter needs the 'ncore' extra")

import hydra  # noqa: E402
from hydra import compose, initialize_config_module  # noqa: E402
from ncore.data import LabelSource  # noqa: E402
from ncore.data.v4 import (  # noqa: E402
    CameraSensorComponent,
    CuboidsComponent,
    LidarSensorComponent,
    PosesComponent,
    SequenceComponentGroupsReader,
)
from omegaconf import OmegaConf  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

import py123d.script  # noqa: E402
from py123d.api.map.arrow.arrow_map_writer import ArrowMapWriter  # noqa: E402
from py123d.api.scene.arrow.arrow_scene_api import ArrowSceneAPI  # noqa: E402
from py123d.api.scene.arrow.modalities.arrow_box_detections_se3 import ArrowBoxDetectionsSE3Writer  # noqa: E402
from py123d.api.scene.arrow.modalities.arrow_camera import ArrowCameraWriter  # noqa: E402
from py123d.api.scene.arrow.modalities.arrow_lidar import ArrowLidarReader, ArrowLidarWriter  # noqa: E402
from py123d.api.utils.arrow_metadata_utils import add_metadata_to_arrow_schema  # noqa: E402
from py123d.datatypes import Timestamp  # noqa: E402
from py123d.datatypes.detections.box_detections import (  # noqa: E402
    BoxDetectionAttributes,
    BoxDetectionSE3,
    BoxDetectionsSE3,
)
from py123d.datatypes.detections.box_detections_metadata import BoxDetectionsSE3Metadata  # noqa: E402
from py123d.datatypes.map_objects.map_objects import TrafficLight  # noqa: E402
from py123d.datatypes.metadata.map_metadata import MapMetadata  # noqa: E402
from py123d.datatypes.sensors.base_camera import Camera, CameraID  # noqa: E402
from py123d.datatypes.sensors.ftheta_camera import FThetaCameraMetadata, FThetaIntrinsics  # noqa: E402
from py123d.datatypes.sensors.lidar import (  # noqa: E402
    Lidar,
    LidarFeature,
    LidarID,
    LidarMergedMetadata,
    LidarMetadata,
)
from py123d.datatypes.vehicle_state.dynamic_state import DynamicStateSE3Index  # noqa: E402
from py123d.datatypes.vehicle_state.ego_state_metadata import EgoStateSE3Metadata  # noqa: E402
from py123d.exporter.ncore.ncore_exporter import (  # noqa: E402
    NUREC_CLASS_NAMES,
    NCoreExportConfig,
    PoseInterpolator,
    _cuboid_observations,
    camera_frame_interval,
    cuboid_observation,
    export_log_to_ncore,
    level_world,
    lidar_sensor_frame,
    lights_near_drive,
    nurec_class_name,
    rig_to_imu,
    scaled_ftheta_parameters,
    traffic_light_observations,
    uncompensate,
)
from py123d.geometry import BoundingBoxSE3, PoseSE3, PoseSE3Index  # noqa: E402
from py123d.parser.registry import (  # noqa: E402
    AV2SensorBoxDetectionLabel,
    NuPlanBoxDetectionLabel,
    NuScenesBoxDetectionLabel,
    PandasetBoxDetectionLabel,
    PhysicalAIAVBoxDetectionLabel,
    WODPerceptionBoxDetectionLabel,
)

from ...api.scene.conftest import (  # noqa: E402
    make_ego_metadata,
    make_log_metadata,
    write_ego_arrow,
    write_sync_arrow,
)


def _pose(yaw: float, pitch: float, roll: float, translation) -> np.ndarray:
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("ZYX", [yaw, pitch, roll]).as_matrix()
    pose[:3, 3] = translation
    return pose


class TestLevelWorld:
    """The world frame of the sequence."""

    def test_level_world_keeps_position_and_yaw_and_drops_pitch_and_roll(self):
        world = level_world(_pose(0.7, 0.05, -0.03, [10.0, 20.0, 3.0]))
        assert world[:3, 3] == pytest.approx([10.0, 20.0, 3.0])
        assert world[:3, 2] == pytest.approx([0.0, 0.0, 1.0])
        assert np.arctan2(world[1, 0], world[0, 0]) == pytest.approx(0.7)


class TestLidarSensorFrame:
    """The sensor frames of the exported lidars."""

    def test_a_spinning_lidar_keeps_its_frame(self):
        lidar_to_rig = _pose(0.0124 * 2, -0.0076, 0.0, [1.126, 0.0, 1.897])
        assert lidar_sensor_frame(lidar_to_rig) == pytest.approx(lidar_to_rig)

    def test_a_forward_looking_lidar_gets_x_along_its_boresight_and_z_up(self):
        lidar_to_rig = np.eye(4)
        lidar_to_rig[:3, :3] = np.array(
            [[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]
        )  # sensor z = rig x (forward)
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


class TestScaledFThetaParameters:
    """The intrinsics of the scaled images."""

    def test_scaled_ftheta_parameters_scale_the_image_and_keep_the_angles(self):
        parameters = scaled_ftheta_parameters(_camera(), 0.5)
        assert parameters.resolution.tolist() == [1920, 1080]
        assert parameters.principal_point == pytest.approx([959.5, 539.5])  # the image centre stays the image centre
        assert parameters.angle_to_pixeldist_poly[1] == pytest.approx(950.0)
        assert parameters.pixeldist_to_angle_poly[1] == pytest.approx(1 / 950.0)
        corner_radius = np.hypot(960.0, 540.0)
        assert parameters.max_angle == pytest.approx(corner_radius / 950.0, rel=1e-5)

    def test_full_scale_keeps_the_intrinsics(self):
        parameters = scaled_ftheta_parameters(_camera(), 1.0)
        assert parameters.resolution.tolist() == [3840, 2160] and parameters.principal_point == pytest.approx(
            [1919.5, 1079.5]
        )


class TestCameraFrameInterval:
    """The readout interval of a camera frame from its one time stamp."""

    def test_a_stamp_at_the_start_of_the_readout(self):
        assert camera_frame_interval(1_000_000, 33_000, "start") == (1_000_000, 1_033_000)

    def test_a_stamp_at_the_end_of_the_readout(self):
        assert camera_frame_interval(1_000_000, 33_000, "end") == (967_000, 1_000_000)

    @pytest.mark.parametrize("timestamp_at", ["start", "end"])
    def test_a_global_shutter_spans_its_stamp_only(self, timestamp_at: str):
        assert camera_frame_interval(1_000_000, 0, timestamp_at) == (1_000_000, 1_000_000)


class TestCuboidObservation:
    """One box as an NCore cuboid observation."""

    def test_a_box_is_placed_in_the_levelled_world_with_its_class_renamed(self):
        world_to_global = _pose(np.pi / 2, 0.0, 0.0, [100.0, 50.0, 2.0])  # the world's x axis points along global y
        box = np.array(
            [100.0, 60.0, 3.0, np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4), 4.5, 1.9, 1.6]
        )  # heading: global y
        observation = cuboid_observation(
            "track_7", PandasetBoxDetectionLabel.CAR, box, 1_000, np.linalg.inv(world_to_global), NCoreExportConfig()
        )
        assert observation.bbox3.centroid == pytest.approx((10.0, 0.0, 1.0))
        assert observation.bbox3.rot == pytest.approx((0.0, 0.0, 0.0), abs=1e-9)
        assert observation.bbox3.dim == pytest.approx((4.5, 1.9, 1.6))
        assert (observation.track_id, observation.class_id, observation.timestamp_us) == (
            "track_7",
            "automobile",
            1_000,
        )
        assert observation.source == LabelSource.AUTOLABEL and observation.reference_frame_id == "world"

    def test_an_unmapped_class_keeps_its_lower_case_name(self):
        box = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
        observation = cuboid_observation(
            "t", NuPlanBoxDetectionLabel.TRAFFIC_CONE, box, 0, np.eye(4), NCoreExportConfig()
        )
        assert observation.class_id == "traffic_cone"


class TestTrafficLightObservations:
    """The traffic lights of the map as boxes that stay in place over the window."""

    def test_a_light_is_a_box_at_both_ends_of_the_window(self):
        world_to_global = _pose(np.pi / 2, 0.0, 0.0, [100.0, 50.0, 2.0])  # the world's x axis points along global y
        pose = PoseSE3(100.0, 60.0, 7.0, np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4))  # facing along global y
        light = TrafficLight.from_pose(18, pose, length=0.3, width=0.4, height=0.8)
        observations = traffic_light_observations(
            [light], (1_000, 31_000), np.linalg.inv(world_to_global), NCoreExportConfig()
        )
        assert [(o.track_id, o.class_id, o.timestamp_us) for o in observations] == [
            ("traffic_light_18", "traffic_light", 1_000),
            ("traffic_light_18", "traffic_light", 31_000),
        ]
        for observation in observations:
            assert observation.bbox3.centroid == pytest.approx((10.0, 0.0, 5.0))
            assert observation.bbox3.rot == pytest.approx((0.0, 0.0, 0.0), abs=1e-9)
            assert observation.bbox3.dim == pytest.approx((0.3, 0.4, 0.8))
            assert observation.source == LabelSource.AUTOLABEL and observation.reference_frame_id == "world"

    def test_the_class_name_of_the_lights_is_an_option_and_none_exports_no_light(self):
        light = TrafficLight.from_pose(3, PoseSE3(0.0, 0.0, 5.0, 1.0, 0.0, 0.0, 0.0))
        named = traffic_light_observations([light], (0, 10), np.eye(4), NCoreExportConfig(traffic_light_class="lamp"))
        assert {o.class_id for o in named} == {"lamp"}
        none = NCoreExportConfig(traffic_light_class=None)
        assert traffic_light_observations([light], (0, 10), np.eye(4), none) == []

    def test_a_light_far_from_every_exported_position_is_left_out(self):
        drive_xy = np.array([[0.0, 0.0], [50.0, 0.0], [100.0, 0.0]])
        beside, ahead, far = (
            TrafficLight.from_pose(object_id, PoseSE3(x, y, 5.0, 1.0, 0.0, 0.0, 0.0))
            for object_id, (x, y) in enumerate([(50.0, 30.0), (180.0, 0.0), (50.0, 400.0)])
        )
        kept = lights_near_drive([beside, ahead, far], drive_xy, max_distance_m=100.0)
        assert [light.object_id for light in kept] == [0, 1]  # 30 m beside the drive, 80 m past its end
        assert lights_near_drive([], drive_xy, max_distance_m=100.0) == []


class TestNuRecClassName:
    """The NuRec class names of the box labels."""

    @pytest.mark.parametrize(
        "label, class_name",
        [
            (NuScenesBoxDetectionLabel.VEHICLE_CAR, "automobile"),
            (NuScenesBoxDetectionLabel.HUMAN_PEDESTRIAN_ADULT, "pedestrian"),
            (NuScenesBoxDetectionLabel.VEHICLE_MOTORCYCLE, "bicycle"),
            (NuPlanBoxDetectionLabel.VEHICLE, "automobile"),
            (WODPerceptionBoxDetectionLabel.TYPE_VEHICLE, "automobile"),
            (AV2SensorBoxDetectionLabel.REGULAR_VEHICLE, "automobile"),
            (PhysicalAIAVBoxDetectionLabel.PERSON, "pedestrian"),
            (PhysicalAIAVBoxDetectionLabel.HEAVY_TRUCK, "heavy_truck"),  # already a NuRec name
            (PandasetBoxDetectionLabel.CAR, "automobile"),  # renamed through cuboid_class_names
        ],
    )
    def test_the_labels_of_every_dataset_get_a_nurec_class(self, label, class_name):
        assert nurec_class_name(label, NUREC_CLASS_NAMES) == class_name

    def test_a_two_wheeler_label_mapped_to_itself_keeps_its_name(self):
        """A label for parked two-wheelers is mapped to itself, so that NuRec does not move its boxes as a bicycle."""
        label = WODPerceptionBoxDetectionLabel.TYPE_CYCLIST
        assert nurec_class_name(label, NUREC_CLASS_NAMES) == "bicycle"
        assert nurec_class_name(label, {**NUREC_CLASS_NAMES, "type_cyclist": "type_cyclist"}) == "type_cyclist"

    def test_moving_classes_get_the_names_of_nurec_s_layers(self):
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


class TestRigToImu:
    """The NCore rig in the IMU frame."""

    def test_the_rig_is_the_rear_axle_on_the_ground(self):
        rear_axle_to_imu = _pose(0.0, 0.0, 0.0, [-1.3, 0.0, -0.2])  # the IMU 1.3 m ahead of the axle, 0.2 m above it
        center_to_imu = _pose(0.0, 0.0, 0.0, [0.1, 0.0, 0.35])  # the box centre 0.55 m above the axle
        rig = rig_to_imu(rear_axle_to_imu, center_to_imu, height=1.5)
        assert rig[:3, 3] == pytest.approx([-1.3, 0.0, -0.2 - 0.2])  # 0.75 m below the centre
        assert rig[:3, :3] == pytest.approx(np.eye(3))

    def test_the_rig_of_an_imu_on_the_ground_at_the_rear_axle_is_the_imu(self):
        rig = rig_to_imu(np.eye(4), _pose(0.0, 0.0, 0.0, [1.3, 0.0, 0.75]), height=1.5)  # centre 0.75 m above the IMU
        assert rig == pytest.approx(np.eye(4))


def _turning_trajectory() -> PoseInterpolator:
    times = np.arange(0, 200_001, 50_000)
    poses = np.stack([_pose(0.4 * t / 1e6, 0.0, 0.0, [15.0 * t / 1e6, 0.0, 0.0]) for t in times])
    return PoseInterpolator(times, poses)


class TestPoseInterpolator:
    """Poses between the ego states."""

    def test_the_pose_interpolator_is_linear_in_position_and_clamped(self):
        poses = _turning_trajectory()
        assert poses([25_000])[0][:3, 3] == pytest.approx([0.375, 0.0, 0.0])
        assert np.arctan2(poses([25_000])[0][1, 0], poses([25_000])[0][0, 0]) == pytest.approx(0.01)
        assert poses([-10, 900_000])[:, 0, 3] == pytest.approx([0.0, 3.0])


class TestUncompensate:
    """Compensated points moved back to where the sensor measured them."""

    def test_uncompensate_puts_every_point_where_the_sensor_saw_it(self):
        poses = _turning_trajectory()
        rng = np.random.default_rng(0)
        point_ts = rng.integers(0, 100_000, 50)
        world = rng.uniform(-20.0, 20.0, (50, 3))  # static points in the global frame
        reference = poses([50_000])[0]
        compensated = (world - reference[:3, 3]) @ reference[:3, :3]  # all in the body frame at 50 ms
        raw = uncompensate(compensated, point_ts, 50_000, poses)
        at_point_time = poses(point_ts)
        assert np.einsum("nij,nj->ni", at_point_time[:, :3, :3], raw) + at_point_time[:, :3, 3] == pytest.approx(world)
        assert not np.allclose(raw, compensated)


NUM_ROWS, TIMESTEP_US = 3, 1_000_000
#: token -> label and the x position in each of the three box frames (None: not seen)
TRACKS = {
    "parked_bicycle": (NuScenesBoxDetectionLabel.VEHICLE_BICYCLE, [5.0, 5.0, 5.4]),
    "ridden_bicycle": (NuScenesBoxDetectionLabel.VEHICLE_BICYCLE, [5.0, 6.5, 5.0]),  # ends where it started
    "parked_motorcycle": (NuScenesBoxDetectionLabel.VEHICLE_MOTORCYCLE, [8.0, 8.0, 8.0]),
    "parked_car": (NuScenesBoxDetectionLabel.VEHICLE_CAR, [9.0, 9.0, 9.0]),
    "briefly_seen_bicycle": (
        NuScenesBoxDetectionLabel.VEHICLE_BICYCLE,
        [None, None, 3.0],
    ),  # one box: parked or not, nobody knows
}


def _exported_tracks(tmp_path: Path, config: NCoreExportConfig) -> set:
    log_dir = tmp_path / "test-dataset_train" / "log_001"
    log_dir.mkdir(parents=True)
    ego_metadata, metadata = (
        make_ego_metadata(),
        BoxDetectionsSE3Metadata(box_detection_label_class=NuScenesBoxDetectionLabel),
    )
    write_ego_arrow(log_dir, NUM_ROWS, TIMESTEP_US, ego_metadata)
    rows = {ego_metadata.modality_key: list(range(NUM_ROWS))}
    write_sync_arrow(log_dir, NUM_ROWS, TIMESTEP_US, make_log_metadata(), rows)
    writer = ArrowBoxDetectionsSE3Writer(log_dir=log_dir, metadata=metadata)
    for row in range(NUM_ROWS):
        boxes = [
            BoxDetectionSE3(
                BoxDetectionAttributes(label, token),
                BoundingBoxSE3(PoseSE3(x[row], 0.0, 0.0, 1.0, 0.0, 0.0, 0.0), 2.0, 1.0, 1.5),
            )
            for token, (label, x) in TRACKS.items()
            if x[row] is not None
        ]
        writer.write_modality(BoxDetectionsSE3(boxes, Timestamp.from_us(row * TIMESTEP_US), metadata))
    writer.close()
    interval = (0, NUM_ROWS * TIMESTEP_US)
    return {o.track_id for o in _cuboid_observations(ArrowSceneAPI(log_dir), log_dir, interval, np.eye(4), config)}


class TestParkedTwoWheelers:
    """Which boxes of a log the exporter writes."""

    def test_parked_two_wheelers_stay_in_the_background(self, tmp_path: Path):
        assert _exported_tracks(tmp_path, NCoreExportConfig()) == {
            "ridden_bicycle",
            "parked_car",
            "briefly_seen_bicycle",
        }

    def test_two_wheelers_seen_for_less_than_the_minimum_time_are_kept(self, tmp_path: Path):
        config = NCoreExportConfig(parked_two_wheeler_min_s=2.5)  # the boxes span 2 s
        assert _exported_tracks(tmp_path, config) == set(TRACKS)

    def test_parked_two_wheelers_are_exported_on_request(self, tmp_path: Path):
        assert _exported_tracks(tmp_path, NCoreExportConfig(parked_two_wheeler_m=None)) == set(TRACKS)


class TestNCoreExportConfig:
    """The options, and that every one can be set from the command line."""

    def test_the_options_hold_no_values_of_one_camera_system(self):
        assert NCoreExportConfig().rolling_shutter_us == 0  # a global shutter, unless the caller knows better

    def test_every_option_is_in_the_command_s_config(self):
        config = OmegaConf.load(
            Path(py123d.script.__file__).parent / "config/export_ncore/default_export_ncore.yaml"
        ).config
        assert {key for key in config if not key.startswith("_")} == {field.name for field in fields(NCoreExportConfig)}
        assert OmegaConf.to_container(config.cuboid_class_names) == NUREC_CLASS_NAMES

    def test_a_class_name_added_on_the_command_line_keeps_the_others(self):
        overrides = [
            "log_dir=log",
            "output_dir=out",
            "+config.cuboid_class_names.parked_two_wheeler=parked_two_wheeler",
        ]
        with initialize_config_module(config_module="py123d.script.config.export_ncore", version_base=None):
            config = hydra.utils.instantiate(compose(config_name="default_export_ncore", overrides=overrides).config)
        assert config.cuboid_class_names == {**NUREC_CLASS_NAMES, "parked_two_wheeler": "parked_two_wheeler"}


EGO_STEP_US, NUM_EGO = 100_000, 11  # 10 Hz for 1 s
SWEEP_US, POINTS_PER_SWEEP = 90_000, 400
#: a rear axle 1.3 m behind and 0.3 m below the IMU; the box centre 0.8 m (half the height) above the rear axle
EGO_METADATA = EgoStateSE3Metadata(
    vehicle_name="test_vehicle",
    width=2.0,
    length=4.5,
    height=1.6,
    wheel_base=2.8,
    center_to_imu_se3=PoseSE3(0.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0),
    rear_axle_to_imu_se3=PoseSE3(-1.3, 0.0, -0.3, 1.0, 0.0, 0.0, 0.0),
)


LIDARS = {
    LidarID.LIDAR_TOP: LidarMetadata("top", LidarID.LIDAR_TOP, PoseSE3(0.2, 0.0, 1.5, 1.0, 0.0, 0.0, 0.0)),
    LidarID.LIDAR_FRONT: LidarMetadata("front", LidarID.LIDAR_FRONT, PoseSE3(2.5, 0.0, 0.3, 1.0, 0.0, 0.0, 0.0)),
}


def _imu_to_global(timestamps_us: np.ndarray) -> np.ndarray:
    """A car at 12 m/s turning at 0.3 rad/s, sampled at the ego states."""
    poses = np.tile(np.eye(4), (len(timestamps_us), 1, 1))
    t = timestamps_us / 1e6
    poses[:, :3, :3] = Rotation.from_euler("Z", (0.5 + 0.3 * t)[:, None]).as_matrix()
    poses[:, :3, 3] = np.stack([100.0 + 12.0 * t, 50.0 + 2.0 * t, 3.0 + 0.1 * t], axis=1)
    return poses


EGO_TS = np.arange(NUM_EGO, dtype=np.int64) * EGO_STEP_US


TRAJECTORY = PoseInterpolator(EGO_TS, _imu_to_global(EGO_TS))  # the exporter interpolates between ego states, too


STATIC_POINTS = np.random.default_rng(7).uniform([-30.0, -30.0, -2.0], [30.0, 30.0, 4.0], (POINTS_PER_SWEEP, 3))
STATIC_POINTS = STATIC_POINTS[np.linalg.norm(STATIC_POINTS[:, :2], axis=1) > 8.0] + [100.0, 50.0, 3.0]


def _write_ego(log_dir: Path, ego_ts: np.ndarray) -> None:
    key = EGO_METADATA.modality_key
    poses = [PoseSE3.from_transformation_matrix(pose).tolist() for pose in _imu_to_global(ego_ts)]
    schema = pa.schema(
        [
            (f"{key}.timestamp_us", pa.int64()),
            (f"{key}.imu_se3", pa.list_(pa.float64(), len(PoseSE3Index))),
            (f"{key}.dynamic_state_se3", pa.list_(pa.float64(), len(DynamicStateSE3Index))),
        ]
    )
    table = pa.table(
        {
            f"{key}.timestamp_us": ego_ts.tolist(),
            f"{key}.imu_se3": poses,
            f"{key}.dynamic_state_se3": [[0.0] * len(DynamicStateSE3Index)] * len(ego_ts),
        },
        schema=add_metadata_to_arrow_schema(schema, EGO_METADATA),
    )
    with pa.OSFile(str(log_dir / f"{key}.arrow"), "wb") as sink, pa.ipc.new_file(sink, table.schema) as writer:
        writer.write_table(table)


def _sweep(start_us: int, lidar_id: LidarID, compensated_to: Optional[int], with_times: bool) -> Lidar:
    """The static points as one lidar measures them during ``[start, start + SWEEP_US]``, in the IMU frame: each at
    its own time, or all compensated into the frame at ``compensated_to``."""
    point_ts = np.linspace(start_us, start_us + SWEEP_US, len(STATIC_POINTS)).astype(np.int64)
    poses = TRAJECTORY(point_ts if compensated_to is None else np.full(len(point_ts), compensated_to))
    xyz = np.einsum("nji,nj->ni", poses[:, :3, :3], STATIC_POINTS - poses[:, :3, 3])
    features = {
        LidarFeature.IDS.serialize(): np.full(len(xyz), lidar_id.value, dtype=np.uint8),
        LidarFeature.INTENSITY.serialize(): np.full(len(xyz), 51, dtype=np.uint8),
    }
    if with_times:
        features[LidarFeature.TIMESTAMPS.serialize()] = point_ts
    return Lidar(
        timestamp=Timestamp.from_us(start_us),
        timestamp_end=Timestamp.from_us(start_us + SWEEP_US),
        metadata=LIDARS[lidar_id],
        point_cloud_3d=xyz.astype(np.float32),
        point_cloud_features=features,
    )


def _write_lidars(log_dir: Path, merged: bool, compensated: Optional[str], with_times: bool) -> None:
    starts = range(0, (NUM_EGO - 1) * EGO_STEP_US, EGO_STEP_US)
    tables = {LidarID.LIDAR_MERGED: list(LIDARS)} if merged else {lidar_id: [lidar_id] for lidar_id in LIDARS}
    for table_id, lidar_ids in tables.items():
        metadata = LidarMergedMetadata(dict(LIDARS)) if merged else LIDARS[table_id]
        writer = ArrowLidarWriter(
            log_dir=log_dir,
            metadata=metadata,
            log_metadata=make_log_metadata(),
            lidar_store_option="binary",
            lidar_codec="ipc",
        )
        for start in starts:
            # "ego_state": the ego state of the sweep's sync row, which is the one after the sweep's start
            reference = {None: None, "start": start, "end": start + SWEEP_US, "ego_state": start + EGO_STEP_US}[
                compensated
            ]
            parts = [_sweep(start, lidar_id, reference, with_times) for lidar_id in lidar_ids]
            features = {
                name: np.concatenate([p.point_cloud_features[name] for p in parts])
                for name in parts[0].point_cloud_features
            }
            writer.write_modality(
                Lidar(
                    timestamp=parts[0].timestamp,
                    timestamp_end=parts[0].timestamp_end,
                    metadata=metadata,
                    point_cloud_3d=np.concatenate([p.point_cloud_3d for p in parts]),
                    point_cloud_features=features,
                )
            )
        writer.close()


def _write_boxes(log_dir: Path) -> None:
    metadata = BoxDetectionsSE3Metadata(box_detection_label_class=NuScenesBoxDetectionLabel)
    writer = ArrowBoxDetectionsSE3Writer(log_dir=log_dir, metadata=metadata)
    for row in range(NUM_EGO):
        box = BoundingBoxSE3(PoseSE3(110.0 + row, 52.0, 3.5, 1.0, 0.0, 0.0, 0.0), 4.5, 1.9, 1.6)
        car = BoxDetectionSE3(BoxDetectionAttributes(NuScenesBoxDetectionLabel.VEHICLE_CAR, "car_1"), box)
        writer.write_modality(BoxDetectionsSE3([car], Timestamp.from_us(row * EGO_STEP_US), metadata))
    writer.close()


CAMERA_WIDTH, CAMERA_HEIGHT = 64, 48


def _write_camera(log_dir: Path) -> None:
    """An F-theta camera with one frame at the time stamp of every ego state."""
    metadata = _camera(CAMERA_WIDTH, CAMERA_HEIGHT)
    writer = ArrowCameraWriter(log_dir, metadata, camera_codec="jpeg_binary")
    for timestamp_us in EGO_TS:
        writer.write_modality(
            Camera(
                metadata=metadata,
                image=np.full((CAMERA_HEIGHT, CAMERA_WIDTH, 3), 128, dtype=np.uint8),
                camera_to_global_se3=PoseSE3.identity(),
                timestamp=Timestamp.from_us(int(timestamp_us)),
            )
        )
    writer.close()


def _make_log(
    tmp_path: Path,
    merged: bool = True,
    compensated: Optional[str] = None,
    with_times: bool = True,
    ego_ts: np.ndarray = EGO_TS,
    lidars_on_sync_rows: bool = True,
    camera: bool = False,
) -> Path:
    """A log of ego states, lidar sweeps and boxes. Sweep ``i`` starts with ego state ``i`` and is on the sync row of
    ego state ``i + 1`` (``lidars_on_sync_rows``), 10 ms after its end."""
    log_dir = tmp_path / "logs" / "test-dataset_train" / "log_001"
    log_dir.mkdir(parents=True)
    _write_ego(log_dir, ego_ts)
    sync_rows: Dict[str, List[Optional[int]]] = {EGO_METADATA.modality_key: list(range(NUM_EGO))}
    if lidars_on_sync_rows:
        lidar_ids = [LidarID.LIDAR_MERGED] if merged else list(LIDARS)
        for lidar_id in lidar_ids:
            sync_rows[f"lidar.{lidar_id.serialize()}"] = [None, *range(NUM_EGO - 1)]
    write_sync_arrow(log_dir, NUM_EGO, EGO_STEP_US, make_log_metadata(), sync_rows)
    _write_lidars(log_dir, merged, compensated, with_times)
    _write_boxes(log_dir)
    if camera:
        _write_camera(log_dir)
    return log_dir


def _write_map(tmp_path: Path, lights_xy: Dict[int, tuple], map_has_z: bool = True) -> None:
    """The map of ``_make_log``'s log, in the log's folder: one traffic light per id, 5 m up at the given place."""
    metadata = MapMetadata("test-dataset", "boston", map_has_z, True, split="test-dataset_train", log_name="log_001")
    writer = ArrowMapWriter(force_map_conversion=True, maps_root=tmp_path / "maps", logs_root=tmp_path / "logs")
    assert writer.reset(metadata)
    for object_id, (x, y) in lights_xy.items():
        writer.write_map_object(TrafficLight.from_pose(object_id, PoseSE3(x, y, 5.0, 1.0, 0.0, 0.0, 0.0)))
    writer.close()


def _read(sequence_json: Path) -> SequenceComponentGroupsReader:
    return SequenceComponentGroupsReader([sequence_json])


def _rays_in_world(reader: SequenceComponentGroupsReader) -> Dict[str, List[np.ndarray]]:
    """Every exported return in the NCore world frame, placed with the rig pose at its own time stamp."""
    poses = next(iter(reader.open_component_readers(PosesComponent.Reader).values()))
    rig_poses, rig_ts = poses.get_dynamic_pose("rig", "world")
    rig_to_world = PoseInterpolator(np.asarray(rig_ts, np.int64), np.asarray(rig_poses, np.float64))
    world = {}
    for name, lidar in reader.open_component_readers(LidarSensorComponent.Reader).items():
        sensor_to_rig = np.asarray(poses.get_static_pose(name, "rig"), np.float64)
        world[name] = []
        for frame_end in lidar.frames_timestamps_us[:, 1]:
            direction = lidar.get_frame_ray_bundle_data(int(frame_end), "direction").astype(np.float64)
            point_ts = lidar.get_frame_ray_bundle_data(int(frame_end), "timestamp_us").astype(np.int64)
            distance = lidar.get_frame_ray_bundle_return_data(int(frame_end), "distance_m", return_index=0)
            in_sensor = direction * distance.astype(np.float64)[:, None]
            in_rig = in_sensor @ sensor_to_rig[:3, :3].T + sensor_to_rig[:3, 3]
            pose = rig_to_world(point_ts)
            world[name].append(np.einsum("nij,nj->ni", pose[:, :3, :3], in_rig) + pose[:, :3, 3])
    return world


def _static_points_in_world(reader: SequenceComponentGroupsReader) -> np.ndarray:
    poses = next(iter(reader.open_component_readers(PosesComponent.Reader).values()))
    global_to_world = np.linalg.inv(np.asarray(poses.get_static_pose("world", "world_global"), np.float64))
    return STATIC_POINTS @ global_to_world[:3, :3].T + global_to_world[:3, 3]


def _assert_rays_hit_the_static_points(sequence_json: Path, lidars: set) -> None:
    reader = _read(sequence_json)
    world = _rays_in_world(reader)
    assert set(world) == lidars
    expected = _static_points_in_world(reader)
    for name, sweeps in world.items():
        assert len(sweeps) == NUM_EGO - 1, name
        for points in sweeps:
            nearest = np.min(np.linalg.norm(points[:, None] - expected[None], axis=2), axis=1)
            assert nearest.max() < 2e-3, name  # float32 storage


class TestExportLogToNCore:
    """A synthetic log exported and read back with NCore's readers: the rays of every lidar land on the static
    points they measured, whatever the lidar storage (merged or per sensor, as measured or compensated)."""

    @pytest.mark.parametrize("merged", [True, False])
    def test_measured_points_land_on_the_static_world(self, tmp_path: Path, merged: bool):
        log_dir = _make_log(tmp_path, merged=merged)
        sequence_json = export_log_to_ncore(log_dir, tmp_path / "out", NCoreExportConfig(cameras=[]))
        _assert_rays_hit_the_static_points(sequence_json, {"lidar_top", "lidar_front"})

    @pytest.mark.parametrize("compensated", ["start", "end"])
    def test_compensated_points_are_moved_back_to_where_they_were_measured(self, tmp_path: Path, compensated: str):
        log_dir = _make_log(tmp_path, compensated=compensated)
        config = NCoreExportConfig(cameras=[], lidar_compensated_to=compensated)
        _assert_rays_hit_the_static_points(
            export_log_to_ncore(log_dir, tmp_path / "out", config), {"lidar_top", "lidar_front"}
        )

    def test_compensated_points_taken_as_measured_miss_the_static_world(self, tmp_path: Path):
        """The check above can fail: a compensated log exported as measured lands off the static points."""
        log_dir = _make_log(tmp_path, compensated="start")
        with pytest.raises(AssertionError):
            _assert_rays_hit_the_static_points(
                export_log_to_ncore(log_dir, tmp_path / "out", NCoreExportConfig(cameras=[])),
                {"lidar_top", "lidar_front"},
            )

    def test_a_log_without_point_time_stamps_needs_the_compensation_time(self, tmp_path: Path):
        log_dir = _make_log(tmp_path, compensated="end", with_times=False)
        with pytest.raises(ValueError, match="lidar_compensated_to"):
            export_log_to_ncore(log_dir, tmp_path / "out", NCoreExportConfig(cameras=[]))
        assert not (tmp_path / "out").exists()  # nothing written
        config = NCoreExportConfig(cameras=[], lidar_compensated_to="end")
        sequence_json = export_log_to_ncore(log_dir, tmp_path / "out", config)
        reader = _read(sequence_json)
        for lidar in reader.open_component_readers(LidarSensorComponent.Reader).values():
            for start, end in lidar.frames_timestamps_us:
                assert set(lidar.get_frame_ray_bundle_data(int(end), "timestamp_us").tolist()) == {
                    int(start) + SWEEP_US
                }
        _assert_rays_hit_the_static_points(sequence_json, {"lidar_top", "lidar_front"})

    def test_the_rig_is_the_rear_axle_on_the_ground(self, tmp_path: Path):
        log_dir = _make_log(tmp_path)
        reader = _read(export_log_to_ncore(log_dir, tmp_path / "out", NCoreExportConfig(cameras=[])))
        bbox = reader.get_sequence_meta().generic_meta_data["vehicle-bbox"]
        assert bbox["centroid"] == pytest.approx([1.3, 0.0, 0.8])  # half the height above the ground
        poses = next(iter(reader.open_component_readers(PosesComponent.Reader).values()))
        assert np.asarray(poses.get_static_pose("lidar_top", "rig"))[:3, 3] == pytest.approx([1.5, 0.0, 1.8])

    def test_an_empty_list_exports_no_lidar_and_an_unknown_id_is_an_error(self, tmp_path: Path):
        log_dir = _make_log(tmp_path)
        reader = _read(export_log_to_ncore(log_dir, tmp_path / "out", NCoreExportConfig(cameras=[], lidars=[])))
        assert reader.open_component_readers(LidarSensorComponent.Reader) == {}
        with pytest.raises(ValueError, match="no lidar"):
            export_log_to_ncore(log_dir, tmp_path / "out2", NCoreExportConfig(cameras=[], lidars=["lidar_back"]))
        assert not (tmp_path / "out2").exists()

    def test_one_lidar_of_a_merged_table(self, tmp_path: Path):
        log_dir = _make_log(tmp_path)
        config = NCoreExportConfig(cameras=[], lidars=["lidar_front"])
        _assert_rays_hit_the_static_points(export_log_to_ncore(log_dir, tmp_path / "out", config), {"lidar_front"})

    def test_unreadable_sweeps_are_left_out(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        log_dir = _make_log(tmp_path)
        read = ArrowLidarReader.read_at_index

        def without_the_third_sweep(index, table, metadata, dataset, **kwargs):
            return None if index == 2 else read(index, table, metadata, dataset, **kwargs)

        monkeypatch.setattr(ArrowLidarReader, "read_at_index", staticmethod(without_the_third_sweep))
        reader = _read(export_log_to_ncore(log_dir, tmp_path / "out", NCoreExportConfig(cameras=[])))
        for lidar in reader.open_component_readers(LidarSensorComponent.Reader).values():
            assert len(lidar.frames_timestamps_us) == NUM_EGO - 2
            assert 2 * EGO_STEP_US not in lidar.frames_timestamps_us[:, 0].tolist()

    def test_sweeps_are_read_by_their_row_whatever_time_the_scene_finds_them_by(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """A scene may find a sweep by its end and not by its start (a log whose points are in the pose at the end of
        their sweep). The exporter does not depend on it: it reads the sweep of each row of the lidar table."""
        log_dir = _make_log(tmp_path)
        read = ArrowSceneAPI.get_lidar_at_timestamp

        def by_the_end_of_the_sweep(self, timestamp, lidar_id, criteria="exact"):
            return read(self, int(timestamp) - SWEEP_US, lidar_id, criteria)

        monkeypatch.setattr(ArrowSceneAPI, "get_lidar_at_timestamp", by_the_end_of_the_sweep)
        sequence_json = export_log_to_ncore(log_dir, tmp_path / "out", NCoreExportConfig(cameras=[]))
        _assert_rays_hit_the_static_points(sequence_json, {"lidar_top", "lidar_front"})

    def test_the_boxes_get_nurec_class_names(self, tmp_path: Path):
        log_dir = _make_log(tmp_path)
        reader = _read(export_log_to_ncore(log_dir, tmp_path / "out", NCoreExportConfig(cameras=[], lidars=[])))
        observations = list(reader.open_component_readers(CuboidsComponent.Reader)["autolabel"].get_observations())
        assert {o.class_id for o in observations} == {"automobile"}
        assert len(observations) == NUM_EGO - 1  # the window is half open at its end

    def test_the_traffic_lights_near_the_drive_are_tracks_beside_the_boxes(self, tmp_path: Path):
        log_dir = _make_log(tmp_path)
        _write_map(tmp_path, {7: (110.0, 70.0), 8: (110.0, 900.0)})  # 20 m and 850 m beside the drive
        reader = _read(export_log_to_ncore(log_dir, tmp_path / "out", NCoreExportConfig(cameras=[], lidars=[])))
        observations = list(reader.open_component_readers(CuboidsComponent.Reader)["autolabel"].get_observations())
        lights = [o for o in observations if o.class_id == "traffic_light"]
        assert [(o.track_id, o.timestamp_us) for o in lights] == [
            ("traffic_light_7", int(EGO_TS[0])),
            ("traffic_light_7", int(EGO_TS[-1])),
        ]
        assert {o.class_id for o in observations} == {"automobile", "traffic_light"}

    def test_a_log_with_traffic_lights_and_no_boxes_has_the_lights(self, tmp_path: Path):
        log_dir = _make_log(tmp_path)
        (log_dir / "box_detections_se3.arrow").unlink()
        _write_map(tmp_path, {7: (110.0, 70.0)})
        reader = _read(export_log_to_ncore(log_dir, tmp_path / "out", NCoreExportConfig(cameras=[], lidars=[])))
        observations = list(reader.open_component_readers(CuboidsComponent.Reader)["autolabel"].get_observations())
        assert {o.track_id for o in observations} == {"traffic_light_7"}

    def test_no_traffic_light_is_exported_with_the_class_set_to_none(self, tmp_path: Path):
        log_dir = _make_log(tmp_path)
        _write_map(tmp_path, {7: (110.0, 70.0)})
        config = NCoreExportConfig(cameras=[], lidars=[], traffic_light_class=None)
        reader = _read(export_log_to_ncore(log_dir, tmp_path / "out", config))
        observations = list(reader.open_component_readers(CuboidsComponent.Reader)["autolabel"].get_observations())
        assert {o.class_id for o in observations} == {"automobile"}

    def test_a_map_without_elevation_has_no_height_for_its_lights(self, tmp_path: Path, caplog):
        log_dir = _make_log(tmp_path)
        _write_map(tmp_path, {7: (110.0, 70.0)}, map_has_z=False)
        with caplog.at_level(logging.WARNING):
            reader = _read(export_log_to_ncore(log_dir, tmp_path / "out", NCoreExportConfig(cameras=[], lidars=[])))
        observations = list(reader.open_component_readers(CuboidsComponent.Reader)["autolabel"].get_observations())
        assert {o.class_id for o in observations} == {"automobile"}
        assert "no elevation" in caplog.text

    def test_boxes_the_scene_cannot_read_are_an_error(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        log_dir = _make_log(tmp_path)
        monkeypatch.setattr(
            ArrowSceneAPI, "get_box_detections_se3_metadata", lambda self: None
        )  # an unknown label class
        with pytest.raises(ValueError, match="box_detections_se3.arrow cannot be read"):
            export_log_to_ncore(log_dir, tmp_path / "out", NCoreExportConfig(cameras=[]))
        assert not (tmp_path / "out").exists()

    @pytest.mark.parametrize("merged", [True, False])
    def test_points_compensated_to_the_sync_rows_ego_state_are_moved_back(self, tmp_path: Path, merged: bool):
        """Points that a parser compensated into the pose of the ego state on the sweep's sync row, in a log that does
        not keep that time with the sweep (a binary lidar table has no load kwargs)."""
        log_dir = _make_log(tmp_path, merged=merged, compensated="ego_state")
        config = NCoreExportConfig(cameras=[], lidar_compensated_to="ego_state")
        _assert_rays_hit_the_static_points(
            export_log_to_ncore(log_dir, tmp_path / "out", config), {"lidar_top", "lidar_front"}
        )

    @pytest.mark.parametrize("wrong", ["start", "end"])
    def test_the_sync_rows_ego_state_is_neither_the_start_nor_the_end_of_the_sweep(self, tmp_path: Path, wrong: str):
        """The check above can fail: taken as compensated to the start or end, the points land off the static ones."""
        log_dir = _make_log(tmp_path, compensated="ego_state")
        config = NCoreExportConfig(cameras=[], lidar_compensated_to=wrong)
        with pytest.raises(AssertionError):
            _assert_rays_hit_the_static_points(
                export_log_to_ncore(log_dir, tmp_path / "out", config), {"lidar_top", "lidar_front"}
            )

    def test_a_sweep_off_the_sync_table_has_no_ego_state_to_be_compensated_to(self, tmp_path: Path):
        log_dir = _make_log(tmp_path, compensated="ego_state", lidars_on_sync_rows=False)
        config = NCoreExportConfig(cameras=[], lidar_compensated_to="ego_state")
        with pytest.raises(ValueError, match="sync row"):
            export_log_to_ncore(log_dir, tmp_path / "out", config)
        assert not (tmp_path / "out").exists()  # nothing written

    def test_points_taken_as_measured_on_a_guess_are_warned_about(self, tmp_path: Path, caplog):
        """A log that does not say whether its points are compensated is exported as measured, with a warning that
        names the option; stating that they are measured exports the same without it."""
        log_dir = _make_log(tmp_path)
        with caplog.at_level(logging.WARNING, logger="py123d.exporter.ncore.ncore_exporter"):
            guessed = export_log_to_ncore(log_dir, tmp_path / "guessed", NCoreExportConfig(cameras=[]))
        warnings = [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]
        assert len(warnings) == 1 and "lidar_compensated_to" in warnings[0] and "lidar.lidar_merged" in warnings[0]
        _assert_rays_hit_the_static_points(guessed, {"lidar_top", "lidar_front"})

        caplog.clear()
        config = NCoreExportConfig(cameras=[], lidar_compensated_to="point_time")
        with caplog.at_level(logging.WARNING, logger="py123d.exporter.ncore.ncore_exporter"):
            stated = export_log_to_ncore(log_dir, tmp_path / "stated", config)
        assert [record for record in caplog.records if record.levelno == logging.WARNING] == []
        _assert_rays_hit_the_static_points(stated, {"lidar_top", "lidar_front"})

    def test_an_unknown_compensation_time_is_an_error(self, tmp_path: Path):
        log_dir = _make_log(tmp_path)
        config = NCoreExportConfig(cameras=[], lidar_compensated_to="middle")
        with pytest.raises(ValueError, match="lidar_compensated_to"):
            export_log_to_ncore(log_dir, tmp_path / "out", config)
        assert not (tmp_path / "out").exists()

    @pytest.mark.parametrize(
        "window, num_ego_states",
        [({"start_s": 5.0}, 0), ({"start_s": 0.25, "duration_s": 0.1}, 1), ({"duration_s": 0.05}, 1)],
        ids=["after the log", "one ego state inside", "shorter than an ego step"],
    )
    def test_a_window_with_fewer_than_two_ego_states_is_an_error(self, tmp_path: Path, window: dict, num_ego_states):
        log_dir = _make_log(tmp_path)
        with pytest.raises(
            ValueError, match=f"start_s=.*duration_s=.*holds {num_ego_states} of the log's {NUM_EGO} ego states"
        ):
            export_log_to_ncore(log_dir, tmp_path / "out", NCoreExportConfig(cameras=[], **window))
        assert not (tmp_path / "out").exists()  # nothing written

    def test_of_ego_states_with_the_same_time_stamp_the_first_is_exported(self, tmp_path: Path):
        ego_ts = np.sort(np.append(EGO_TS, EGO_TS[[4, 4, 7]]))
        log_dir = _make_log(tmp_path, ego_ts=ego_ts)
        sequence_json = export_log_to_ncore(log_dir, tmp_path / "out", NCoreExportConfig(cameras=[]))
        reader = _read(sequence_json)
        poses = next(iter(reader.open_component_readers(PosesComponent.Reader).values()))
        _, rig_ts = poses.get_dynamic_pose("rig", "world")
        assert np.asarray(rig_ts, np.int64).tolist() == EGO_TS.tolist()
        _assert_rays_hit_the_static_points(sequence_json, {"lidar_top", "lidar_front"})

    def test_ego_states_that_all_share_one_time_stamp_are_an_error(self, tmp_path: Path):
        log_dir = _make_log(tmp_path, ego_ts=np.zeros(NUM_EGO, dtype=np.int64))
        with pytest.raises(ValueError, match="holds 1 of the log's 11 ego states"):
            export_log_to_ncore(log_dir, tmp_path / "out", NCoreExportConfig(cameras=[], lidars=[]))
        assert not (tmp_path / "out").exists()

    @pytest.mark.parametrize(
        "timestamp_at, first_frame, last_frame",
        [
            # the frame stamped with the first ego state starts before the window, so the second frame is the first
            ("end", (EGO_STEP_US - 33_000, EGO_STEP_US), (EGO_TS[-1] - 33_000, EGO_TS[-1])),
            ("start", (0, 33_000), (EGO_TS[-2], EGO_TS[-2] + 33_000)),
        ],
    )
    def test_a_camera_frame_spans_the_readout_before_or_after_its_time_stamp(
        self, tmp_path: Path, timestamp_at: str, first_frame: tuple, last_frame: tuple
    ):
        """A log stamps a frame at the start or at the end of its readout (the NCore parser: at its end)."""
        log_dir = _make_log(tmp_path, camera=True)
        config = NCoreExportConfig(
            lidars=[], image_scale=1.0, rolling_shutter_us=33_000, camera_timestamp_at=timestamp_at
        )
        reader = _read(export_log_to_ncore(log_dir, tmp_path / "out", config))
        frames = reader.open_component_readers(CameraSensorComponent.Reader)["ftcam_f0"].frames_timestamps_us
        assert len(frames) == NUM_EGO - 1
        assert tuple(int(t) for t in frames[0]) == first_frame and tuple(int(t) for t in frames[-1]) == last_frame

    def test_an_unknown_instant_of_the_camera_time_stamp_is_an_error(self, tmp_path: Path):
        log_dir = _make_log(tmp_path, camera=True)
        config = NCoreExportConfig(lidars=[], camera_timestamp_at="middle")
        with pytest.raises(ValueError, match="camera_timestamp_at"):
            export_log_to_ncore(log_dir, tmp_path / "out", config)
        assert not (tmp_path / "out").exists()
