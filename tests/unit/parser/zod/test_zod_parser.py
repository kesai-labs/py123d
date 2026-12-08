from pathlib import Path

import numpy as np
import pytest

from py123d.datatypes import BoxDetectionsSE3, EgoStateSE3
from py123d.datatypes.sensors.lidar import LidarFeature, LidarID
from py123d.geometry import BoundingBoxSE3
from py123d.parser.base_dataset_parser import ParsedCamera, ParsedLidar
from py123d.parser.registry import ZodBoxDetectionLabel
from py123d.parser.zod.utils.zod_utils import (
    ZodEgoMotion,
    zod_diode_to_lidar_ids_and_channels,
    zod_objects_to_boxes,
    zod_scan_time_us,
    zod_time_to_us,
)
from py123d.parser.zod.zod_parser import ZodParser
from py123d.parser.zod.zod_sensor_io import load_zod_point_cloud_data_from_path

from .zod_fixtures import (
    KEYFRAME_OFFSET_US,
    LIDAR_TO_EGO,
    SCAN_PERIOD_US,
    T0_US,
    constant_velocity_pose,
    write_entry,
    write_sequence,
    write_trainval,
    zod_object,
    zod_time_str,
)

FRAME_SCAN_INDICES = range(21)  # a frame: the keyframe scan (10) and the ten scans before and after it


def _write_frame(root: Path, frame_id: str, scan_indices=FRAME_SCAN_INDICES, **kwargs):
    return write_entry(root, f"single_frames/{frame_id}", frame_id, scan_indices, 10, **kwargs)


def _of_type(modalities, cls):
    return [modality for modality in modalities if isinstance(modality, cls)]


def test_zod_times_convert_to_exact_epoch_microseconds():
    assert zod_time_to_us("2020-11-21T09:44:55.445654Z") == 1_605_951_895_445_654
    assert zod_time_to_us("2020-11-21T09:44:55Z") == 1_605_951_895_000_000
    assert zod_scan_time_us("a/b/009158_india_2020-11-21T09:44:54.306192Z.npy") == 1_605_951_894_306_192
    assert zod_time_to_us(zod_time_str(T0_US + 123)) == T0_US + 123


def test_splits_come_from_the_trainval_file_of_their_version_without_blacklisted_or_incomplete_frames(tmp_path: Path):
    train_a = _write_frame(tmp_path, "000001")
    train_blacklisted = _write_frame(tmp_path, "000002")
    train_without_lidar = _write_frame(tmp_path, "000003", write_lidar=False)
    val_a = _write_frame(tmp_path, "000004")
    write_trainval(
        tmp_path, "frames", "full", [train_a, train_blacklisted, train_without_lidar], [val_a], [train_blacklisted]
    )
    write_trainval(tmp_path, "frames", "mini", [val_a], [], [])

    def logs(**kwargs):
        parser = ZodParser(zod_data_root=tmp_path, **kwargs)
        return [(p.get_log_metadata().split, p.get_log_metadata().log_name) for p in parser.get_log_parsers()]

    assert logs(splits=["zod_train", "zod_val"]) == [("zod_train", "000001"), ("zod_val", "000004")]
    assert logs(splits=["zod_train", "zod_val"], log_names=["000004"]) == [("zod_val", "000004")]
    assert logs(splits=["zod-mini_train"]) == [("zod-mini_train", "000004")]
    with pytest.raises(AssertionError):
        logs(splits=["zod-sequences_train"])  # no trainval-sequences-full.json
    with pytest.raises(AssertionError):
        logs(splits=["zod_test"])


def test_every_scan_is_a_sweep_and_the_keyframe_scan_is_the_one_nearest_the_keyframe_time(tmp_path: Path):
    objects = [zod_object("uuid-1", "Pedestrian", "Pedestrian", location=[-3.0, 12.0, -0.8], size=(0.6, 0.6, 1.7))]
    keyframe_time_us = T0_US + 10 * SCAN_PERIOD_US + KEYFRAME_OFFSET_US
    info = _write_frame(tmp_path, "000001", objects=objects, image_times_us=[keyframe_time_us])
    write_trainval(tmp_path, "frames", "mini", [info], [], [])
    (log_parser,) = ZodParser(splits=["zod-mini_train"], zod_data_root=tmp_path).get_log_parsers()

    rows = list(log_parser.iter_modalities_sync())

    # All 21 scans of the frame, each compensated to its file-name time plus the keyframe offset.
    assert [row.timestamp.time_us for row in rows] == [
        T0_US + k * SCAN_PERIOD_US + KEYFRAME_OFFSET_US for k in range(21)
    ]
    for row in rows:
        (ego_state,) = _of_type(row.modalities, EgoStateSE3)
        (lidar,) = _of_type(row.modalities, ParsedLidar)
        assert ego_state.timestamp == row.timestamp
        assert ego_state.imu_se3.x == pytest.approx(constant_velocity_pose(row.timestamp.time_us)[0, 3])
        assert lidar.load_kwargs["target_timestamp_us"] == row.timestamp.time_us
        assert lidar.load_kwargs["is_compensated"] is False  # the flag of ZOD Frames
        assert lidar.start_timestamp.time_us <= row.timestamp.time_us <= lidar.end_timestamp.time_us
        assert set(lidar.metadata.keys()) == {LidarID.LIDAR_TOP, LidarID.LIDAR_SIDE_RIGHT, LidarID.LIDAR_SIDE_LEFT}
    # The keyframe image and the boxes belong to the keyframe scan (index 10) only.
    assert [len(_of_type(row.modalities, ParsedCamera)) for row in rows] == [int(k == 10) for k in range(21)]
    assert [len(_of_type(row.modalities, BoxDetectionsSE3)) for row in rows] == [int(k == 10) for k in range(21)]
    (box,) = list(_of_type(rows[10].modalities, BoxDetectionsSE3)[0])
    assert box.attributes.track_token == "uuid-1" and box.attributes.label == ZodBoxDetectionLabel.PEDESTRIAN
    assert box.bounding_box_se3.center_se3.x == pytest.approx(constant_velocity_pose(keyframe_time_us)[0, 3] + 13.06)


def test_a_frame_without_images_has_no_camera(tmp_path: Path):
    info = _write_frame(tmp_path, "000001")
    write_trainval(tmp_path, "frames", "full", [info], [], [])
    (log_parser,) = ZodParser(splits=["zod_train"], zod_data_root=tmp_path).get_log_parsers()
    assert not [m for m in log_parser.iter_modalities_async() if isinstance(m, ParsedCamera)]


def test_the_diode_index_gives_the_lidar_and_its_channel():
    lidar_ids, channels = zod_diode_to_lidar_ids_and_channels(np.array([1, 128, 129, 144, 145, 160]))
    top, right, left = int(LidarID.LIDAR_TOP), int(LidarID.LIDAR_SIDE_RIGHT), int(LidarID.LIDAR_SIDE_LEFT)
    assert lidar_ids.tolist() == [top, top, right, right, left, left]
    assert channels.tolist() == [0, 127, 0, 15, 0, 15]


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


def _is_compensated(info, scan_path: Path) -> bool:
    (flag,) = [
        f["is_compensated"] for f in info["lidar_frames"]["velodyne"] if Path(f["filepath"]).name == scan_path.name
    ]
    return flag


def _load(scan_path: Path, root: Path, info, target_us: int, is_compensated=None):
    kwargs = {"target_timestamp_us": target_us, "ego_motion_path": info["ego_motion_path"]}
    flag = _is_compensated(info, scan_path) if is_compensated is None else is_compensated
    return load_zod_point_cloud_data_from_path(
        scan_path, root, {**kwargs, "calibration_path": info["calibration_path"], "is_compensated": flag}
    )


@pytest.mark.parametrize("subset, compensated", [("single_frames", False), ("sequences", True)])
def test_a_static_point_lands_where_it_is_at_the_target_time(tmp_path: Path, subset: str, compensated: bool):
    """ZOD stores the scans of Sequences and Drives compensated to their file-name time (``is_compensated`` true), and
    the scans of Frames not compensated: each point in the lidar frame at its own time (false). The ego drives at
    10 m/s along x; a static point, measured at any time of the scan, lands where it is at the target time in the
    reference frame: its world position minus the ego position at the target time. Loaded with the other flag, the
    points measured 57 ms before and after the file-name time would land 1.14 m apart."""
    world_points = np.array([[20.0, 5.0, 0.5]] * 5 + [[-10.0, -3.0, 1.0]] * 5)
    relative_times_us = np.tile(np.array([-57_000, -20_000, 0, 30_000, 57_000]), 2)
    info = write_entry(
        tmp_path,
        f"{subset}/000001",
        "000001",
        [0, 10],
        10,
        world_points=world_points,
        relative_times_us=relative_times_us,
    )
    scan_path = tmp_path / subset / "000001/lidar_velodyne" / f"000001_india_{zod_time_str(T0_US)}.npy"
    target_us = T0_US + KEYFRAME_OFFSET_US
    assert _is_compensated(info, scan_path) is compensated

    xyz, features = _load(scan_path, tmp_path, info, target_us)

    assert xyz == pytest.approx(world_points - constant_velocity_pose(target_us)[:3, 3], abs=1e-4)
    assert features[LidarFeature.TIMESTAMPS.serialize()].tolist() == (T0_US + relative_times_us).tolist()
    wrong, _ = _load(scan_path, tmp_path, info, target_us, is_compensated=not compensated)
    assert np.ptp(wrong[:5, 0]) == pytest.approx(1.14, abs=1e-3)


def test_the_parser_passes_the_compensation_flag_of_each_scan_to_the_loader(tmp_path: Path):
    write_trainval(tmp_path, "frames", "full", [_write_frame(tmp_path, "000001")], [], [])
    write_trainval(tmp_path, "sequences", "full", [write_sequence(tmp_path, "000002")], [], [])
    for split, expected in (("zod_train", False), ("zod-sequences_train", True)):
        (log_parser,) = ZodParser(splits=[split], zod_data_root=tmp_path).get_log_parsers()
        lidars = [m for row in log_parser.iter_modalities_sync() for m in _of_type(row.modalities, ParsedLidar)]
        assert len(lidars) > 0 and {lidar.load_kwargs["is_compensated"] for lidar in lidars} == {expected}


def test_ego_returns_are_removed_in_the_lidar_frame(tmp_path: Path):
    # In the lidar frame (x right, y forward): one point on the ego roof, one 10 m ahead.
    world_points = np.array([[1.06 + 1.0, 0.5, 1.7 - 0.5], [1.06 + 10.0, 0.0, 1.7]])
    info = _write_frame(tmp_path, "000001", [0], world_points=world_points, relative_times_us=np.array([0, 0]))
    scan_path = tmp_path / "single_frames/000001/lidar_velodyne" / f"000001_india_{zod_time_str(T0_US)}.npy"
    xyz, _ = _load(scan_path, tmp_path, info, T0_US)
    assert xyz == pytest.approx(np.array([[11.06, 0.0, 1.7]]), abs=1e-4)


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
    assert boxes[0, :3] == pytest.approx(ego_to_global[:3, :3] @ center_ego + ego_to_global[:3, 3])
    box = BoundingBoxSE3.from_array(boxes[0])
    assert box.center_se3.yaw == pytest.approx(ego_yaw)
    assert (box.length, box.width, box.height) == pytest.approx((4.5, 1.9, 1.6))
