"""Ego pose interpolation of the nuPlan parser, from poses read once per log."""

import sqlite3
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("nuplan")  # the nuPlan devkit (extra "nuplan")

from py123d.parser.nuplan.nuplan_parser import NuplanLogParser  # noqa: E402
from py123d.parser.nuplan.utils.nuplan_sql_helper import (  # noqa: E402
    get_all_ego_poses_from_db,
    interpolate_ego_pose,
)

_YAW_90 = [np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)]
# (timestamp, x, y, z, qw, qx, qy, qz), inserted out of order
_POSES = [
    (2_000, 10.0, 20.0, 2.0, *_YAW_90),
    (1_000, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
    (3_000, 30.0, 20.0, 2.0, *_YAW_90),
]


@pytest.fixture
def ego_poses(tmp_path: Path):
    log_file = tmp_path / "log.db"
    with sqlite3.connect(log_file) as connection:
        connection.execute(
            "CREATE TABLE ego_pose (timestamp INTEGER, x REAL, y REAL, z REAL, qw REAL, qx REAL, qy REAL, qz REAL)"
        )
        connection.executemany("INSERT INTO ego_pose VALUES (?, ?, ?, ?, ?, ?, ?, ?)", _POSES)
    return get_all_ego_poses_from_db(str(log_file))


def test_poses_are_sorted_by_timestamp(ego_poses):
    timestamps, poses = ego_poses
    assert timestamps.tolist() == [1_000, 2_000, 3_000]
    assert poses[:, 0].tolist() == [0.0, 10.0, 30.0]


@pytest.mark.parametrize(
    ("timestamp_us", "logged_timestamp_us"),
    [(999, 1_000), (1_000, 1_000), (2_000, 2_000), (3_000, 3_000), (3_001, 3_000)],
)
def test_boundaries_and_exact_timestamps_return_a_logged_pose(ego_poses, timestamp_us, logged_timestamp_us):
    logged = {timestamp: list(pose) for timestamp, *pose in _POSES}
    assert interpolate_ego_pose(*ego_poses, timestamp_us).tolist() == logged[logged_timestamp_us]


def test_between_two_poses_position_is_linear_and_orientation_is_slerped(ego_poses):
    pose = interpolate_ego_pose(*ego_poses, 1_250)
    yaw_22_5 = [np.cos(np.pi / 16), 0.0, 0.0, np.sin(np.pi / 16)]
    np.testing.assert_allclose(pose.array, [2.5, 5.0, 0.5, *yaw_22_5], atol=1e-12)


def test_orientation_takes_the_short_way_when_the_quaternion_sign_flips(ego_poses):
    timestamps, poses = ego_poses
    flipped = poses.copy()
    flipped[1, 3:] *= -1
    rotation = interpolate_ego_pose(timestamps, poses, 1_250).rotation_matrix
    np.testing.assert_allclose(interpolate_ego_pose(timestamps, flipped, 1_250).rotation_matrix, rotation, atol=1e-12)


def test_log_without_cameras_does_not_read_the_database(tmp_path: Path):
    parser = NuplanLogParser("nuplan_val", tmp_path / "missing.db", tmp_path, tmp_path / "no_sensors")
    assert list(parser._iter_pinhole_cameras()) == []
