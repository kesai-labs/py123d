from __future__ import annotations

from typing import Iterator, List, Tuple

import numpy as np
import numpy.typing as npt

from py123d.common.utils.dependencies import check_dependencies
from py123d.datatypes.detections.box_detections import BoxDetectionAttributes, BoxDetectionSE3
from py123d.geometry import BoundingBoxSE3, EulerAngles, PoseSE3, Vector3D
from py123d.geometry.utils.constants import DEFAULT_PITCH, DEFAULT_ROLL
from py123d.geometry.utils.rotation_utils import slerp_quaternion_arrays
from py123d.parser.nuplan.utils.nuplan_constants import NUPLAN_DETECTION_NAME_DICT

check_dependencies(modules=["nuplan"], optional_name="nuplan")
from nuplan.database.nuplan_db.query_session import execute_many


def get_box_detections_for_lidarpc_token_from_db(log_file: str, token: str) -> List[BoxDetectionSE3]:
    """Gets the box detections for a given Lidar point cloud token from the NuPlan database."""

    query = """
        SELECT  c.name AS category_name,
                lb.x,
                lb.y,
                lb.z,
                lb.yaw,
                lb.width,
                lb.length,
                lb.height,
                lb.vx,
                lb.vy,
                lb.vz,
                lb.token,
                lb.track_token,
                lp.timestamp
        FROM lidar_box AS lb
        INNER JOIN track AS t
            ON t.token = lb.track_token
        INNER JOIN category AS c
            ON c.token = t.category_token
        INNER JOIN lidar_pc AS lp
            ON lp.token = lb.lidar_pc_token
        WHERE lp.token = ?
    """

    box_detections: List[BoxDetectionSE3] = []

    for row in execute_many(query, (bytearray.fromhex(token),), log_file):
        quaternion = EulerAngles(roll=DEFAULT_ROLL, pitch=DEFAULT_PITCH, yaw=row["yaw"]).quaternion
        bounding_box = BoundingBoxSE3(
            center_se3=PoseSE3(
                x=row["x"],
                y=row["y"],
                z=row["z"],
                qw=quaternion.qw,
                qx=quaternion.qx,
                qy=quaternion.qy,
                qz=quaternion.qz,
            ),
            length=row["length"],
            width=row["width"],
            height=row["height"],
        )
        box_detection = BoxDetectionSE3(
            attributes=BoxDetectionAttributes(
                label=NUPLAN_DETECTION_NAME_DICT[row["category_name"]],
                track_token=row["track_token"].hex(),
            ),
            bounding_box_se3=bounding_box,
            velocity_3d=Vector3D(x=row["vx"], y=row["vy"], z=row["vz"]),
        )
        box_detections.append(box_detection)

    return box_detections


def get_all_ego_poses_from_db(log_file: str) -> Tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]]:
    """Reads all ego poses of a log, sorted by timestamp, for :func:`interpolate_ego_pose`.

    :param log_file: Path to the nuPlan ``.db`` log file.
    :return: Timestamps in microseconds (N,) and poses as x, y, z, qw, qx, qy, qz rows (N, 7).
    """
    rows = execute_many(
        "SELECT ep.x, ep.y, ep.z, ep.qw, ep.qx, ep.qy, ep.qz, ep.timestamp FROM ego_pose AS ep ORDER BY ep.timestamp",
        (),
        log_file,
    )
    table = [tuple(row) for row in rows]
    if len(table) == 0:
        raise ValueError(f"No ego poses found in log file {log_file}")
    timestamps = np.array([row[7] for row in table], dtype=np.int64)
    poses = np.array([row[:7] for row in table], dtype=np.float64)
    return timestamps, poses


def interpolate_ego_pose(
    timestamps: npt.NDArray[np.int64], poses: npt.NDArray[np.float64], timestamp_us: int
) -> PoseSE3:
    """Interpolates the ego pose at an arbitrary timestamp between the two bracketing ego poses.

    Uses linear interpolation for position and SLERP for orientation. If the timestamp falls exactly on an ego pose
    or outside the range, the nearest boundary pose is returned.

    :param timestamps: Sorted, unique ego pose timestamps in microseconds, from :func:`get_all_ego_poses_from_db`.
    :param poses: Ego poses as x, y, z, qw, qx, qy, qz rows, from :func:`get_all_ego_poses_from_db`.
    :param timestamp_us: Target timestamp in microseconds.
    :return: Interpolated ego pose as a :class:`PoseSE3`.
    """
    # The last pose at or before the timestamp, and the first pose after it
    after = int(np.searchsorted(timestamps, timestamp_us, side="right"))
    before = after - 1

    if before < 0:
        return PoseSE3.from_array(poses[after])
    if after == len(timestamps) or int(timestamps[before]) == timestamp_us:
        return PoseSE3.from_array(poses[before])

    t0 = int(timestamps[before])
    t1 = int(timestamps[after])
    alpha = float(timestamp_us - t0) / float(t1 - t0)
    position = (1.0 - alpha) * poses[before, :3] + alpha * poses[after, :3]
    quaternion = slerp_quaternion_arrays(poses[before, 3:], poses[after, 3:], np.array(alpha))
    return PoseSE3.from_R_t(rotation=quaternion, translation=position)


# ------------------------------------------------------------------------------------------------------------------
# Native-rate iterators for async conversion
# ------------------------------------------------------------------------------------------------------------------


def iter_all_ego_poses_from_db(log_file: str) -> Iterator:
    """Yields all ego pose rows sorted by timestamp."""
    query = """
        SELECT ep.x, ep.y, ep.z, ep.qw, ep.qx, ep.qy, ep.qz,
               ep.vx, ep.vy, ep.vz,
               ep.acceleration_x, ep.acceleration_y, ep.acceleration_z,
               ep.angular_rate_x, ep.angular_rate_y, ep.angular_rate_z,
               ep.timestamp
        FROM ego_pose AS ep
        ORDER BY ep.timestamp
    """
    yield from execute_many(query, (), log_file)


def iter_all_lidar_pc_from_db(log_file: str) -> Iterator:
    """Yields all lidar_pc rows (token, filename, timestamp) sorted by timestamp."""
    query = """
        SELECT lpc.token, lpc.filename, lpc.timestamp
        FROM lidar_pc AS lpc
        ORDER BY lpc.timestamp
    """
    yield from execute_many(query, (), log_file)


def iter_all_images_from_db(log_file: str) -> Iterator:
    """Yields all image rows with camera channel, sorted by timestamp."""
    query = """
        SELECT i.filename_jpg, i.timestamp, c.channel
        FROM image AS i
        INNER JOIN camera AS c ON c.token = i.camera_token
        ORDER BY i.timestamp
    """
    yield from execute_many(query, (), log_file)


def iter_all_box_detections_from_db(log_file: str) -> Iterator:
    """Yields all box detection rows with lidar_pc timestamp, sorted by timestamp."""
    query = """
        SELECT c.name AS category_name,
               lb.x, lb.y, lb.z, lb.yaw,
               lb.width, lb.length, lb.height,
               lb.vx, lb.vy, lb.vz,
               lb.token, lb.track_token,
               lp.timestamp
        FROM lidar_box AS lb
        INNER JOIN track AS t
            ON t.token = lb.track_token
        INNER JOIN category AS c
            ON c.token = t.category_token
        INNER JOIN lidar_pc AS lp
            ON lp.token = lb.lidar_pc_token
        ORDER BY lp.timestamp
    """
    yield from execute_many(query, (), log_file)


def iter_all_traffic_lights_from_db(log_file: str) -> Iterator:
    """Yields all traffic light status rows with lidar_pc timestamp, sorted by timestamp."""
    query = """
        SELECT tls.lane_connector_id, tls.status, lpc.timestamp
        FROM traffic_light_status AS tls
        INNER JOIN lidar_pc AS lpc
            ON lpc.token = tls.lidar_pc_token
        ORDER BY lpc.timestamp
    """
    yield from execute_many(query, (), log_file)
