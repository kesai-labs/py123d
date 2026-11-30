"""Tiny synthetic ZOD folders with the layout of the ZOD download and the devkit's ``Information`` entries:
``trainval-<subset>-<version>.json``, ``single_frames/<id>/`` and ``sequences/<id>/`` (calibration, ego motion, lidar
scans as structured ``.npy``, front camera images, the radar file, ``oxts.hdf5``, ``vehicle_data.hdf5`` and the
annotations)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import cv2
import numpy as np

T0_US = 1_605_951_894_306_192  # 2020-11-21T09:44:54.306192Z, the first scan of mini frame 009158
SCAN_PERIOD_US = 111_073
CAMERA_PERIOD_US = 99_010  # 10.1 Hz
RADAR_PERIOD_US = 60_000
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
# The front camera (x right, y down, z forward), 2 m ahead of the rear axle and 1.1 m above it.
CAMERA_TO_EGO = np.array(
    [
        [0.0, 0.0, 1.0, 2.0],
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, -1.0, 0.0, 1.1],
        [0.0, 0.0, 0.0, 1.0],
    ]
)
# The front radar (x forward, y left, z up), at the front bumper.
RADAR_TO_EGO = np.array([[1.0, 0.0, 0.0, 3.7], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.5], [0.0, 0.0, 0.0, 1.0]])

# A small image (the real one is 3848x2168) with the distortion of mini frame 009158.
IMAGE_WIDTH, IMAGE_HEIGHT = 96, 54
CAMERA_MATRIX = [[46.43, 0.0, 47.95, 0.0], [0.0, 46.43, 27.88, 0.0], [0.0, 0.0, 1.0, 0.0]]
CAMERA_DISTORTION = [-0.005929819386850717, -0.05365762817412967, 0.06591502408612318, -0.02476903349497533]

NPY_DTYPE = [("timestamp", "<i4"), ("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("intensity", "u1"), ("diode_index", "u1")]
RADAR_DTYPE = [
    ("scan_index", "<u4"),
    ("timestamp", "<i8"),
    ("radar_range", "<f4"),
    ("azimuth_angle", "<f4"),
    ("elevation_angle", "<f4"),
    ("range_rate", "<f4"),
    ("amplitude", "<f4"),
    ("validity", "i1"),
    ("mode", "u1"),
    ("quality", "u1"),
]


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


def calibration(with_radar: bool = False) -> Dict:
    front = {
        "camera_type": "kannala",
        "intrinsics": CAMERA_MATRIX,
        "extrinsics": CAMERA_TO_EGO.tolist(),
        "lidar_extrinsics": LIDAR_TO_EGO.tolist(),
        "image_dimensions": [IMAGE_WIDTH, IMAGE_HEIGHT],
        "distortion": CAMERA_DISTORTION,
        "undistortion": [0.0, 0.0, 0.0, 0.0],
        "field_of_view": [121.16, 67.29],
        "xi": None,
    }
    if with_radar:
        front["radar_extrinsics"] = RADAR_TO_EGO.tolist()
    return {"FC": front}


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


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def _write_ego_motion(path: Path, times_us: Sequence[int], pose_fn: Callable[[int], np.ndarray]) -> None:
    _write_json(
        path,
        {
            "poses": [pose_fn(t).tolist() for t in times_us],
            "velocities": [[0.0, 0.0, 0.0]] * len(times_us),
            "accelerations": [[0.0, 0.0, 0.0]] * len(times_us),
            "angular_rates": [[0.0, 0.0, 0.0]] * len(times_us),
            "timestamps": [t / 1e6 for t in times_us],
            "origin_lat_lon": [57.7, 11.9],
        },
    )


def _write_image(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH, 3), dtype=np.uint8)
    image[:, : IMAGE_WIDTH // 2] = (40, 80, 120)
    cv2.imwrite(str(path), image)


def _write_entry(
    root: Path,
    entry_dir: str,
    entry_id: str,
    scan_indices: Sequence[int],
    keyframe_scan_index: int,
    num_ego_samples: int,
    objects: Optional[List[Dict]],
    world_points: Optional[np.ndarray],
    relative_times_us: Optional[np.ndarray],
    pose_fn: Callable[[int], np.ndarray],
    write_lidar: bool,
    image_times_us: Sequence[int],
    with_radar: bool,
    annotations: Optional[Dict[str, object]],
) -> Dict:
    folder = root / entry_dir
    keyframe_time_us = T0_US + keyframe_scan_index * SCAN_PERIOD_US + KEYFRAME_OFFSET_US
    _write_json(folder / "calibration.json", calibration(with_radar))
    ego_times_us = sorted({T0_US + k * SCAN_PERIOD_US for k in range(num_ego_samples)} | {keyframe_time_us})
    _write_ego_motion(folder / "ego_motion.json", ego_times_us, pose_fn)
    _write_json(folder / "metadata.json", {"country_code": "SE", "road_type": "city", "time_of_day": "day"})

    annotation_files = {"object_detection": objects or []}
    annotation_files.update(annotations or {})
    for project, content in annotation_files.items():
        _write_json(folder / "annotations" / f"{project}.json", content)

    if world_points is None:
        world_points = np.array([[20.0, 5.0, 0.5], [-10.0, -3.0, 1.0], [5.0, 30.0, 2.0]])
    if relative_times_us is None:
        relative_times_us = np.linspace(-50_000, 50_000, len(world_points)).astype(np.int64)
    lidar_frames = []
    for k in scan_indices:
        scan_time_us = T0_US + k * SCAN_PERIOD_US
        path = folder / "lidar_velodyne" / f"{entry_id}_india_{zod_time_str(scan_time_us)}.npy"
        if write_lidar:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, make_scan(scan_time_us, world_points, relative_times_us, pose_fn))
        lidar_frames.append(
            {"filepath": str(path.relative_to(root)), "time": zod_time_str(scan_time_us), "is_compensated": False}
        )

    camera_frames: Dict[str, List[Dict]] = {"front_blur": [], "front_dnat": []}
    for time_us in image_times_us:
        for anonymization in ("blur", "dnat"):
            path = folder / f"camera_front_{anonymization}" / f"{entry_id}_india_{zod_time_str(time_us)}.jpg"
            _write_image(path)
            camera_frames[f"front_{anonymization}"].append(
                {"filepath": str(path.relative_to(root)), "time": zod_time_str(time_us), "height": 54, "width": 96}
            )

    return {
        "id": entry_id,
        "start_time": zod_time_str(T0_US),
        "end_time": zod_time_str(T0_US + max(scan_indices) * SCAN_PERIOD_US),
        "keyframe_time": zod_time_str(keyframe_time_us),
        "calibration_path": f"{entry_dir}/calibration.json",
        "ego_motion_path": f"{entry_dir}/ego_motion.json",
        "metadata_path": f"{entry_dir}/metadata.json",
        "oxts_path": f"{entry_dir}/oxts.hdf5",
        "vehicle_data_path": None,
        "annotations": {
            project: {"filepath": f"{entry_dir}/annotations/{project}.json", "project": project}
            for project in annotation_files
        },
        "camera_frames": camera_frames,
        "lidar_frames": {"velodyne": lidar_frames},
    }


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
    with_image: bool = False,
    annotations: Optional[Dict[str, object]] = None,
) -> Dict:
    """Writes one frame folder and returns its frame info (as in ``trainval-frames-<version>.json``).

    Scan ``k`` has the file-name time ``T0 + k * SCAN_PERIOD_US``; the ego motion has a pose at every scan time of
    the 21 scans of a ZOD frame and one at the keyframe time. ``with_image`` writes the keyframe image (blur and dnat).
    """
    keyframe_time_us = T0_US + keyframe_scan_index * SCAN_PERIOD_US + KEYFRAME_OFFSET_US
    return _write_entry(
        root, f"single_frames/{frame_id}", frame_id, scan_indices, keyframe_scan_index, num_ego_samples, objects,
        world_points, relative_times_us, pose_fn, write_lidar, [keyframe_time_us] if with_image else [], False,
        annotations,
    )  # fmt: skip


def write_sequence(
    root: Path,
    sequence_id: str,
    num_scans: int = 9,
    keyframe_scan_index: int = 4,
    objects: Optional[List[Dict]] = None,
    annotations: Optional[Dict[str, object]] = None,
    num_radar_scans: int = 16,
    with_vehicle_data: bool = True,
    subset_dir: str = "sequences",
) -> Dict:
    """Writes one sequence (or drive) folder: ``num_scans`` lidar scans, images at 10.1 Hz, a radar file with scans
    every 60 ms, ``oxts.hdf5`` and ``vehicle_data.hdf5``; returns its info."""
    entry_dir = f"{subset_dir}/{sequence_id}"
    image_times_us = [
        T0_US + 5_000 + k * CAMERA_PERIOD_US for k in range(int(num_scans * SCAN_PERIOD_US / CAMERA_PERIOD_US))
    ]
    info = _write_entry(
        root, entry_dir, sequence_id, range(num_scans), keyframe_scan_index, num_scans, objects, None, None,
        constant_velocity_pose, True, image_times_us, True, annotations,
    )  # fmt: skip
    folder = root / entry_dir

    radar = np.zeros(2 * num_radar_scans, dtype=RADAR_DTYPE)
    for scan in range(num_radar_scans):
        rows = radar[2 * scan : 2 * scan + 2]
        rows["scan_index"] = scan
        rows["timestamp"] = (T0_US + scan * RADAR_PERIOD_US) * 1000  # nanoseconds
        rows["radar_range"] = [10.0, 20.0]
        rows["azimuth_angle"] = [0.0, np.pi / 2]
        rows["elevation_angle"] = [0.0, 0.0]
        rows["range_rate"] = [-1.5, 0.5]
        rows["amplitude"] = [30.0, 40.0]
        rows["validity"] = 1
        rows["quality"] = [80, 90]
    radar_path = folder / "radar_front" / f"{sequence_id}_india_{zod_time_str(T0_US)}.npy"
    radar_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(radar_path, radar)
    info["radar_frames"] = {"front": [{"filepath": str(radar_path.relative_to(root)), "time": info["keyframe_time"]}]}

    if with_vehicle_data:
        _write_oxts(folder / "oxts.hdf5", num_scans)
        _write_vehicle_data(folder / "vehicle_data.hdf5", num_scans)
        info["vehicle_data_path"] = f"{entry_dir}/vehicle_data.hdf5"
    return info


OXTS_LEAP_SECONDS = 18
OXTS_GPS_EPOCH_S = datetime(1980, 1, 6, tzinfo=timezone.utc).timestamp()


def _write_oxts(path: Path, num_scans: int) -> None:
    import h5py

    # 100 Hz from 0.2 s before the first scan to 0.4 s after the last one (the real files cover -5 s to +25 s).
    times_us = np.arange(T0_US - 200_000, T0_US + (num_scans - 1) * SCAN_PERIOD_US + 400_000, 10_000)
    n = len(times_us)
    with h5py.File(path, "w") as file:
        file["timestamp"] = times_us / 1e6 - OXTS_GPS_EPOCH_S - OXTS_LEAP_SECONDS
        file["leapSeconds"] = np.full(n, OXTS_LEAP_SECONDS, dtype=np.float64)
        file["poses"] = np.tile(np.eye(4), (n, 1, 1))
        file["angularRateX"] = np.zeros(n)
        file["angularRateY"] = np.zeros(n)
        file["angularRateZ"] = np.full(n, -10.0)  # deg/s about z down: a left turn
        file["accelerationX"] = np.full(n, 0.5)
        file["accelerationY"] = np.zeros(n)
        file["accelerationZ"] = np.full(n, -9.81)
        file["posLat"] = np.full(n, 57.7)
        file["posLon"] = np.full(n, 11.9)
        file["posAlt"] = np.full(n, 30.0)
        file["stdDevPosNorth"] = np.full(n, 0.03)
        file["stdDevPosEast"] = np.full(n, 0.04)
        file["stdDevPosDown"] = np.full(n, 0.05)
        file["satellites"] = np.full(n, 17.0)
        file["velForward"] = np.full(n, 10.0)
        file["velNorth"] = np.full(n, 6.0)
        file["velEast"] = np.full(n, 8.0)
        file["velDown"] = np.full(n, 0.1)


def _write_vehicle_data(path: Path, num_scans: int) -> None:
    import h5py

    # 50 Hz signals and a 1 Hz satellite fix (with a repeated time stamp) over 2 s before and after the log (the real
    # files cover about an hour).
    times_ns = np.arange(T0_US - 2_000_000, T0_US + 3_000_000, 20_000) * 1000
    satellite_ns = np.array([T0_US - 1_000_000, T0_US, T0_US, T0_US + 1_500_000]) * 1000
    with h5py.File(path, "w") as file:
        controls = file.create_group("ego_vehicle_controls")
        controls["timestamp/nanoseconds/value"] = times_ns
        controls["steering_wheel_angle/angle/radians/value"] = np.full(len(times_ns), 0.1)
        controls["acceleration_pedal/ratio/unitless/value"] = np.full(len(times_ns), 12.0)
        controls["turn_indicator_status/state"] = np.ones(len(times_ns), dtype=np.int64)
        state = file.create_group("ego_vehicle_data")
        state["timestamp/nanoseconds/value"] = times_ns
        state["lon_vel_data/velocity/meters_per_second/value"] = np.full(len(times_ns), 10.0)
        satellite = file.create_group("satellite")
        satellite["timestamp/nanoseconds/value"] = satellite_ns
        satellite["latposn/nanodegrees/value"] = np.full(len(satellite_ns), 57_700_000_000, dtype=np.int64)
        satellite["longposn/nanodegrees/value"] = np.full(len(satellite_ns), 11_900_000_000, dtype=np.int64)
        satellite["altitude/meters/value"] = np.full(len(satellite_ns), 31.0)
        satellite["nrof_satellites/unitless/value"] = np.full(len(satellite_ns), 9, dtype=np.int64)


def write_trainval(
    root: Path, version: str, train: List[Dict], val: List[Dict], blacklisted: List[Dict], subset: str = "frames"
) -> None:
    (root / f"trainval-{subset}-{version}.json").write_text(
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
