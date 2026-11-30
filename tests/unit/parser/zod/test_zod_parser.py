import json
from pathlib import Path

import numpy as np
import pytest

from py123d.datatypes import BoxDetectionsSE3, EgoStateSE3
from py123d.datatypes.sensors.lidar import LidarFeature, LidarID
from py123d.parser.base_dataset_parser import ParsedLidar
from py123d.parser.registry import ZodBoxDetectionLabel
from py123d.parser.zod.utils.zod_utils import (
    ZodEgoMotion,
    zod_diode_to_lidar_ids_and_channels,
    zod_objects_to_boxes,
    zod_scan_time_us,
    zod_time_to_us,
)
from py123d.parser.zod.zod_parser import ZodParser, select_zod_scans
from py123d.parser.zod.zod_sensor_io import load_zod_point_cloud_data_from_path

from .zod_fixtures import (
    KEYFRAME_OFFSET_US,
    LIDAR_TO_EGO,
    SCAN_PERIOD_US,
    T0_US,
    constant_velocity_pose,
    write_frame,
    write_trainval,
    zod_object,
    zod_time_str,
)

FULL_SCAN_INDICES = [2, 4, 6, 8, 10]  # the full download keeps the keyframe scan and the scans 2, 4, 6, 8 before it


def _modalities(modalities_sync, cls):
    return [modality for modality in modalities_sync.modalities if isinstance(modality, cls)]


# --- Times -------------------------------------------------------------------------------------------------------


def test_zod_times_convert_to_exact_epoch_microseconds():
    assert zod_time_to_us("2020-11-21T09:44:55.445654Z") == 1_605_951_895_445_654
    assert zod_time_to_us("2020-11-21T09:44:55Z") == 1_605_951_895_000_000
    assert zod_scan_time_us("a/b/009158_india_2020-11-21T09:44:54.306192Z.npy") == 1_605_951_894_306_192
    assert zod_time_to_us(zod_time_str(T0_US + 123)) == T0_US + 123


# --- Splits ------------------------------------------------------------------------------------------------------


def test_splits_come_from_the_trainval_file_without_blacklisted_or_incomplete_frames(tmp_path: Path):
    train_a = write_frame(tmp_path, "000001", FULL_SCAN_INDICES)
    train_blacklisted = write_frame(tmp_path, "000002", FULL_SCAN_INDICES)
    train_without_lidar = write_frame(tmp_path, "000003", FULL_SCAN_INDICES, write_lidar=False)
    val_a = write_frame(tmp_path, "000004", FULL_SCAN_INDICES)
    write_trainval(tmp_path, "full", [train_a, train_blacklisted, train_without_lidar], [val_a], [train_blacklisted])

    def logs(**kwargs):
        parser = ZodParser(zod_data_root=tmp_path, **kwargs)
        return [(p.get_log_metadata().split, p.get_log_metadata().log_name) for p in parser.get_log_parsers()]

    assert logs(splits=["zod_train", "zod_val"]) == [("zod_train", "000001"), ("zod_val", "000004")]
    assert logs(splits=["zod_val"]) == [("zod_val", "000004")]
    assert logs(splits=["zod_train", "zod_val"], log_names=["000004"]) == [("zod_val", "000004")]
    with pytest.raises(AssertionError):
        logs(splits=["zod_train"], version="mini")  # no trainval-frames-mini.json
    with pytest.raises(AssertionError):
        logs(splits=["zod_test"])


# --- Keyframe scan selection -------------------------------------------------------------------------------------


def _scan_paths(indices):
    return [Path(f"000001_india_{zod_time_str(T0_US + k * SCAN_PERIOD_US)}.npy") for k in indices]


def test_the_keyframe_scan_is_the_scan_nearest_the_keyframe_time_and_the_scans_after_it_are_optional():
    keyframe_time_us = T0_US + 10 * SCAN_PERIOD_US + KEYFRAME_OFFSET_US
    # Full download: the keyframe scan and the scans 2, 4, 6, 8 before it, given in any order.
    selected, keyframe_index = select_zod_scans(_scan_paths([10, 4, 2, 8, 6]), keyframe_time_us)
    assert selected == _scan_paths(FULL_SCAN_INDICES) and keyframe_index == 4

    # Mini: 21 scans; by default up to the keyframe scan, optionally all of them.
    selected, keyframe_index = select_zod_scans(_scan_paths(range(21)), keyframe_time_us)
    assert selected == _scan_paths(range(11)) and keyframe_index == 10
    selected, keyframe_index = select_zod_scans(_scan_paths(range(21)), keyframe_time_us, True)
    assert selected == _scan_paths(range(21)) and keyframe_index == 10

    # A keyframe time nearer to the next scan selects that one.
    selected, keyframe_index = select_zod_scans(_scan_paths(range(21)), T0_US + 10 * SCAN_PERIOD_US + 60_000)
    assert keyframe_index == 11 and len(selected) == 12


# --- Lidar ids -----------------------------------------------------------------------------------------------------


def test_the_diode_index_gives_the_lidar_and_its_channel():
    lidar_ids, channels = zod_diode_to_lidar_ids_and_channels(np.array([1, 128, 129, 144, 145, 160]))
    top, right, left = int(LidarID.LIDAR_TOP), int(LidarID.LIDAR_SIDE_RIGHT), int(LidarID.LIDAR_SIDE_LEFT)
    assert lidar_ids.tolist() == [top, top, right, right, left, left]
    assert channels.tolist() == [0, 127, 0, 15, 0, 15]


# --- Ego motion and motion compensation -------------------------------------------------------------------------


def test_ego_poses_are_interpolated_and_extrapolated_at_most_100_ms():
    times_us = np.array([0, 100_000, 200_000], dtype=np.int64)
    poses = np.stack([constant_velocity_pose(T0_US + t) for t in times_us])
    yaw = np.deg2rad(10.0)
    poses[2, :3, :3] = [[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]]
    ego_motion = ZodEgoMotion(times_us, poses)
    middle = ego_motion.pose_at(150_000)
    assert middle[0, 3] == pytest.approx(1.5)
    assert np.arctan2(middle[1, 0], middle[0, 0]) == pytest.approx(yaw / 2)  # SLERP
    assert ego_motion.pose_at(-50_000)[0, 3] == pytest.approx(-0.5)  # constant velocity before the first pose
    with pytest.raises(AssertionError):
        ego_motion.pose_at(-150_000)


def test_ego_dynamics_of_a_constant_velocity_ego():
    times_us = np.arange(0, 1_000_001, 100_000, dtype=np.int64)
    ego_motion = ZodEgoMotion(times_us, np.stack([constant_velocity_pose(T0_US + t) for t in times_us]))
    dynamic_state = ego_motion.dynamic_state_at(500_000, 100_000)
    assert dynamic_state.velocity_3d.array == pytest.approx([10.0, 0.0, 0.0])
    assert dynamic_state.acceleration_3d.array == pytest.approx([0.0, 0.0, 0.0])
    assert ego_motion.dynamic_state_at(0, 100_000).velocity_3d.x == pytest.approx(10.0)  # one-sided at the ends


def test_points_of_a_constant_velocity_ego_are_compensated_to_the_target_time(tmp_path: Path):
    """The ego drives at 10 m/s along x; a static point measured at any time of the scan lands where it is at the
    target time in the reference frame: its world position minus the ego position at the target time."""
    world_points = np.array([[20.0, 5.0, 0.5]] * 5 + [[-10.0, -3.0, 1.0]] * 5)
    relative_times_us = np.tile(np.array([-57_000, -20_000, 0, 30_000, 57_000]), 2)
    info = write_frame(tmp_path, "000001", [0, 10], world_points=world_points, relative_times_us=relative_times_us)
    scan_path = tmp_path / info["lidar_frames"]["velodyne"][0]["filepath"]  # scan 0: its first points precede the poses
    target_us = T0_US + KEYFRAME_OFFSET_US

    xyz, features = load_zod_point_cloud_data_from_path(
        scan_path,
        tmp_path,
        {
            "target_timestamp_us": target_us,
            "ego_motion_path": info["ego_motion_path"],
            "calibration_path": info["calibration_path"],
            "remove_ego_returns": True,
        },
    )

    expected = world_points - constant_velocity_pose(target_us)[:3, 3]
    assert xyz == pytest.approx(expected, abs=1e-4)
    assert features[LidarFeature.TIMESTAMPS.serialize()].tolist() == (T0_US + relative_times_us).tolist()
    # Without compensation, the points measured 57 ms before and after would be 1.14 m apart.
    raw = np.load(scan_path)
    raw_ego = np.stack([raw["x"], raw["y"], raw["z"]], axis=-1) @ LIDAR_TO_EGO[:3, :3].T + LIDAR_TO_EGO[:3, 3]
    assert np.ptp(raw_ego[:5, 0]) == pytest.approx(1.14, abs=1e-3)


def test_ego_returns_are_removed_in_the_lidar_frame(tmp_path: Path):
    # In the lidar frame (x right, y forward): one point on the ego roof, one 10 m ahead.
    world_points = np.array([[1.06 + 1.0, 0.5, 1.7 - 0.5], [1.06 + 10.0, 0.0, 1.7]])
    info = write_frame(tmp_path, "000001", [0], world_points=world_points, relative_times_us=np.array([0, 0]))
    scan_path = tmp_path / info["lidar_frames"]["velodyne"][0]["filepath"]
    kwargs = {
        "target_timestamp_us": T0_US,
        "ego_motion_path": info["ego_motion_path"],
        "calibration_path": info["calibration_path"],
    }
    assert len(load_zod_point_cloud_data_from_path(scan_path, tmp_path, {**kwargs, "remove_ego_returns": True})[0]) == 1
    assert (
        len(load_zod_point_cloud_data_from_path(scan_path, tmp_path, {**kwargs, "remove_ego_returns": False})[0]) == 2
    )


# --- Boxes -----------------------------------------------------------------------------------------------------------


def test_a_box_in_the_lidar_frame_is_placed_in_the_global_frame_with_the_keyframe_ego_pose():
    """ZOD gives the box in the VLS-128 frame (x right, y forward): a yaw of 90 degrees about the lidar z axis points
    the box length forward, i.e. yaw 0 in the reference frame, and the ego pose adds its own yaw."""
    ego_yaw = np.deg2rad(30.0)
    ego_to_global = np.eye(4)
    ego_to_global[:3, :3] = [[np.cos(ego_yaw), -np.sin(ego_yaw), 0], [np.sin(ego_yaw), np.cos(ego_yaw), 0], [0, 0, 1]]
    ego_to_global[:3, 3] = [100.0, 50.0, 1.0]
    objects = [
        zod_object("a", "Vehicle", "Car", location=[2.0, 30.0, -0.9], yaw_in_lidar=np.pi / 2, size=(4.5, 1.9, 1.6)),
        zod_object("b", "Vehicle", "Car"),  # 2D box only: skipped
        zod_object("c", "PoleObject", "Inconclusive", location=[1.4e16, 0.0, 2.0]),  # annotation error: skipped
    ]

    boxes, labels, tokens = zod_objects_to_boxes(objects, LIDAR_TO_EGO, ego_to_global)

    assert tokens == ["a"] and labels == [ZodBoxDetectionLabel.VEHICLE_CAR]
    center_ego = np.array([1.06 + 30.0, -2.0, 1.7 - 0.9])  # 30 m ahead of the lidar, 2 m to the right
    expected_center = ego_to_global[:3, :3] @ center_ego + ego_to_global[:3, 3]
    assert boxes[0, :3] == pytest.approx(expected_center)
    from py123d.geometry import BoundingBoxSE3

    box = BoundingBoxSE3.from_array(boxes[0])
    assert box.center_se3.yaw == pytest.approx(ego_yaw)
    assert (box.length, box.width, box.height) == pytest.approx((4.5, 1.9, 1.6))


# --- Log parser ----------------------------------------------------------------------------------------------------


def test_a_frame_becomes_a_log_of_sweeps_up_to_the_keyframe_with_the_boxes_at_the_keyframe(tmp_path: Path):
    objects = [zod_object("uuid-1", "Pedestrian", "Pedestrian", location=[-3.0, 12.0, -0.8], size=(0.6, 0.6, 1.7))]
    info = write_frame(tmp_path, "000001", FULL_SCAN_INDICES, objects=objects)
    write_trainval(tmp_path, "full", [info], [], [])
    (log_parser,) = ZodParser(splits=["zod_train"], zod_data_root=tmp_path).get_log_parsers()

    rows = list(log_parser.iter_modalities_sync())

    keyframe_time_us = T0_US + 10 * SCAN_PERIOD_US + KEYFRAME_OFFSET_US
    expected_times_us = [T0_US + k * SCAN_PERIOD_US + KEYFRAME_OFFSET_US for k in FULL_SCAN_INDICES]
    assert [row.timestamp.time_us for row in rows] == expected_times_us
    assert rows[-1].timestamp.time_us == keyframe_time_us
    for row in rows:
        (ego_state,) = _modalities(row, EgoStateSE3)
        (lidar,) = _modalities(row, ParsedLidar)
        assert ego_state.timestamp == row.timestamp
        assert ego_state.imu_se3.x == pytest.approx(constant_velocity_pose(row.timestamp.time_us)[0, 3])
        assert ego_state.dynamic_state_se3.velocity_3d.x == pytest.approx(10.0)
        assert lidar.load_kwargs["target_timestamp_us"] == row.timestamp.time_us
        assert lidar.start_timestamp.time_us <= row.timestamp.time_us <= lidar.end_timestamp.time_us
        assert set(lidar.metadata.keys()) == {LidarID.LIDAR_TOP, LidarID.LIDAR_SIDE_RIGHT, LidarID.LIDAR_SIDE_LEFT}

    assert [len(_modalities(row, BoxDetectionsSE3)) for row in rows] == [0, 0, 0, 0, 1]
    (boxes,) = _modalities(rows[-1], BoxDetectionsSE3)
    (box,) = list(boxes)
    assert box.attributes.track_token == "uuid-1"
    assert box.attributes.label == ZodBoxDetectionLabel.PEDESTRIAN
    assert box.bounding_box_se3.center_se3.x == pytest.approx(
        constant_velocity_pose(keyframe_time_us)[0, 3] + 1.06 + 12.0
    )


def test_the_trainval_paths_are_relative_to_the_data_root(tmp_path: Path):
    info = write_frame(tmp_path, "000001", FULL_SCAN_INDICES)
    write_trainval(tmp_path, "mini", [info], [], [])
    (log_parser,) = ZodParser(splits=["zod_train"], zod_data_root=tmp_path, version="mini").get_log_parsers()
    lidar = _modalities(next(iter(log_parser.iter_modalities_sync())), ParsedLidar)[0]
    assert not Path(lidar._relative_path).is_absolute()
    assert (tmp_path / lidar._relative_path).exists()
    assert json.loads(json.dumps(lidar.load_kwargs)) == lidar.load_kwargs  # stored as JSON with the "path" option
