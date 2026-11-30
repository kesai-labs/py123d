"""Tiny synthetic ZOD Frames folders: ``trainval-frames-<version>.json`` and ``single_frames/<id>/`` with the layout of
the ZOD download (calibration, ego motion, lidar scans as structured ``.npy`` and the object annotations)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

T0_US = 1_605_951_894_306_192  # 2020-11-21T09:44:54.306192Z, the first scan of mini frame 009158
SCAN_PERIOD_US = 111_073
KEYFRAME_OFFSET_US = 28_732  # keyframe (camera) time after the file-name time of the keyframe scan

# The VLS-128 frame of ZOD: x right, y forward, z up (columns: lidar axes in the reference frame), 1.06 m ahead of the
# rear axle and 1.7 m above it.
LIDAR_TO_EGO = np.array(
    [
        [0.0, 1.0, 0.0, 1.06],
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 1.7],
        [0.0, 0.0, 0.0, 1.0],
    ]
)

NPY_DTYPE = [("timestamp", "<i4"), ("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("intensity", "u1"), ("diode_index", "u1")]


def zod_time_str(time_us: int) -> str:
    """Epoch microseconds -> ZOD time string."""
    return (datetime(1970, 1, 1, tzinfo=timezone.utc) + timedelta(microseconds=int(time_us))).strftime(
        "%Y-%m-%dT%H:%M:%S.%fZ"
    )


def constant_velocity_pose(time_us: int, speed_mps: float = 10.0) -> np.ndarray:
    """Pose of the reference frame of an ego driving along the local x axis at constant speed (at x = 0 at T0)."""
    pose = np.eye(4)
    pose[0, 3] = speed_mps * (time_us - T0_US) / 1e6
    return pose


def make_scan(
    scan_time_us: int,
    world_points: np.ndarray,
    relative_times_us: np.ndarray,
    pose_fn: Callable[[int], np.ndarray] = constant_velocity_pose,
    diode_index: Optional[np.ndarray] = None,
) -> np.ndarray:
    """A scan measuring static world points: each point in the lidar frame at its own time."""
    scan = np.zeros(len(world_points), dtype=NPY_DTYPE)
    for i, (point, relative_us) in enumerate(zip(world_points, relative_times_us)):
        ego_to_world = pose_fn(scan_time_us + int(relative_us))
        lidar_to_world = ego_to_world @ LIDAR_TO_EGO
        point_lidar = np.linalg.inv(lidar_to_world) @ np.append(point, 1.0)
        scan[i]["x"], scan[i]["y"], scan[i]["z"] = point_lidar[:3]
    scan["timestamp"] = relative_times_us
    scan["intensity"] = 100
    scan["diode_index"] = diode_index if diode_index is not None else 1
    return scan


def write_frame(
    root: Path,
    frame_id: str,
    scan_indices: Sequence[int],
    keyframe_scan_index: int = 10,
    num_ego_samples: int = 21,
    objects: Optional[List[Dict]] = None,
    world_points: Optional[np.ndarray] = None,
    relative_times_us: Optional[np.ndarray] = None,
    pose_fn: Callable[[int], np.ndarray] = constant_velocity_pose,
    write_lidar: bool = True,
) -> Dict:
    """Writes one frame folder and returns its frame info (as in ``trainval-frames-<version>.json``).

    Scan ``k`` has the file-name time ``T0 + k * SCAN_PERIOD_US``; the ego motion has a pose at every scan time of
    the 21 scans of a ZOD frame and one at the keyframe time.
    """
    frame_dir = root / "single_frames" / frame_id
    lidar_dir = frame_dir / "lidar_velodyne"
    (frame_dir / "annotations").mkdir(parents=True, exist_ok=True)
    keyframe_time_us = T0_US + keyframe_scan_index * SCAN_PERIOD_US + KEYFRAME_OFFSET_US

    calibration = {"FC": {"lidar_extrinsics": LIDAR_TO_EGO.tolist(), "extrinsics": np.eye(4).tolist()}}
    (frame_dir / "calibration.json").write_text(json.dumps(calibration))

    ego_times_us = sorted([T0_US + k * SCAN_PERIOD_US for k in range(num_ego_samples)] + [keyframe_time_us])
    ego_motion = {
        "poses": [pose_fn(t).tolist() for t in ego_times_us],
        "velocities": [[0.0, 0.0, 0.0]] * len(ego_times_us),
        "accelerations": [[0.0, 0.0, 0.0]] * len(ego_times_us),
        "angular_rates": [[0.0, 0.0, 0.0]] * len(ego_times_us),
        "timestamps": [t / 1e6 for t in ego_times_us],
        "origin_lat_lon": [57.7, 11.9],
    }
    (frame_dir / "ego_motion.json").write_text(json.dumps(ego_motion))
    (frame_dir / "annotations" / "object_detection.json").write_text(json.dumps(objects or []))

    if world_points is None:
        world_points = np.array([[20.0, 5.0, 0.5], [-10.0, -3.0, 1.0], [5.0, 30.0, 2.0]])
    if relative_times_us is None:
        relative_times_us = np.linspace(-50_000, 50_000, len(world_points)).astype(np.int64)

    lidar_frames = []
    for k in scan_indices:
        scan_time_us = T0_US + k * SCAN_PERIOD_US
        path = lidar_dir / f"{frame_id}_india_{zod_time_str(scan_time_us)}.npy"
        if write_lidar:
            lidar_dir.mkdir(parents=True, exist_ok=True)
            np.save(path, make_scan(scan_time_us, world_points, relative_times_us, pose_fn))
        lidar_frames.append(
            {"filepath": str(path.relative_to(root)), "time": zod_time_str(scan_time_us), "is_compensated": False}
        )

    return {
        "id": frame_id,
        "keyframe_time": zod_time_str(keyframe_time_us),
        "calibration_path": f"single_frames/{frame_id}/calibration.json",
        "ego_motion_path": f"single_frames/{frame_id}/ego_motion.json",
        "metadata_path": f"single_frames/{frame_id}/metadata.json",
        "oxts_path": f"single_frames/{frame_id}/oxts.hdf5",
        "annotations": {
            "object_detection": {"filepath": f"single_frames/{frame_id}/annotations/object_detection.json"}
        },
        "lidar_frames": {"velodyne": lidar_frames},
    }


def write_trainval(root: Path, version: str, train: List[Dict], val: List[Dict], blacklisted: List[Dict]) -> None:
    (root / f"trainval-frames-{version}.json").write_text(
        json.dumps({"train": train, "val": val, "blacklisted": blacklisted})
    )


def zod_object(
    uuid: str,
    object_class: str,
    object_type: Optional[str],
    location: Optional[Sequence[float]] = None,
    yaw_in_lidar: float = 0.0,
    size: Sequence[float] = (4.0, 1.8, 1.5),
) -> Dict:
    """An object of ``object_detection.json``; with ``location`` it has a 3D box (yaw about the lidar z axis)."""
    properties: Dict = {"annotation_uuid": uuid, "class": object_class, "unclear": object_type is None}
    if object_type is not None:
        properties["type"] = object_type
    if location is not None:
        properties.update(
            {
                "location_3d": {"type": "Point", "coordinates": list(location)},
                "orientation_3d_qw": float(np.cos(yaw_in_lidar / 2)),
                "orientation_3d_qx": 0,
                "orientation_3d_qy": 0,
                "orientation_3d_qz": float(np.sin(yaw_in_lidar / 2)),
                "size_3d_length": size[0],
                "size_3d_width": size[1],
                "size_3d_height": size[2],
            }
        )
    return {
        "geometry": {"type": "MultiPoint", "coordinates": [[0, 0], [1, 0], [1, 1], [0, 1]]},
        "properties": properties,
    }
