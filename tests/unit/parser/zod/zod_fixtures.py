"""Tiny synthetic ZOD folders with the layout of the ZOD download: ``trainval-<subset>-<version>.json`` and the entry
folders (calibration, ego motion, lidar scans as structured ``.npy``, front camera images, object annotations and, with
h5py, the OxTS and vehicle data files)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import cv2
import numpy as np

from py123d.api.scene.arrow.arrow_log_writer import ArrowLogWriter, SyncConfig
from py123d.api.scene.arrow.arrow_scene_api import ArrowSceneAPI
from py123d.api.scene.arrow.utils.log_writer_config import LogWriterConfig
from py123d.parser.zod.zod_parser import ZodParser

T0_US = 1_605_951_894_306_192  # 2020-11-21T09:44:54.306192Z, the first scan of mini frame 009158
SCAN_PERIOD_US = 111_073
CAMERA_PERIOD_US = 99_010  # 10.1 Hz
KEYFRAME_OFFSET_US = 28_732  # keyframe (camera) time after the file-name time of the keyframe scan

# The VLS-128 frame of ZOD: x right, y forward, z up (columns: lidar axes in the reference frame), 1.06 m ahead of the
# rear axle and 1.7 m above it.
LIDAR_TO_EGO = np.array([[0.0, 1.0, 0.0, 1.06], [-1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.7], [0.0, 0.0, 0.0, 1.0]])
# The front camera (x right, y down, z forward), 2 m ahead of the rear axle and 1.1 m above it.
CAMERA_TO_EGO = np.array([[0.0, 0.0, 1.0, 2.0], [-1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 1.1], [0.0, 0.0, 0.0, 1.0]])
# The front radar, 3.852 m ahead of the rear axle (the extrinsic of all ZOD sequences).
RADAR_TO_EGO = np.array([[1.0, 0.0, 0.0, 3.852], [0.0, 1.0, 0.0, -0.006], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
RADAR_PERIOD_US = 60_000
# A small image (the real one is 3848x2168) with the distortion of mini frame 009158.
IMAGE_WIDTH, IMAGE_HEIGHT = 96, 54
CALIBRATION = {
    "FC": {
        "camera_type": "kannala",
        "intrinsics": [[46.43, 0.0, 47.95, 0.0], [0.0, 46.43, 27.88, 0.0], [0.0, 0.0, 1.0, 0.0]],
        "extrinsics": CAMERA_TO_EGO.tolist(),
        "lidar_extrinsics": LIDAR_TO_EGO.tolist(),
        "radar_extrinsics": RADAR_TO_EGO.tolist(),
        "image_dimensions": [IMAGE_WIDTH, IMAGE_HEIGHT],
        "distortion": [-0.005929819386850717, -0.05365762817412967, 0.06591502408612318, -0.02476903349497533],
    }
}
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
    compensated: bool,
    pose_fn: Callable[[int], np.ndarray] = constant_velocity_pose,
) -> np.ndarray:
    """A scan measuring static world points, each at its own time, as ZOD stores scans: ``compensated`` (Sequences and
    Drives), every point in the lidar frame at the scan's file-name time; not (Frames), every point in the lidar frame
    at its own time."""
    scan = np.zeros(len(world_points), dtype=NPY_DTYPE)
    for i, (point, relative_time_us) in enumerate(zip(world_points, relative_times_us)):
        lidar_to_world = pose_fn(scan_time_us + (0 if compensated else int(relative_time_us))) @ LIDAR_TO_EGO
        scan[i]["x"], scan[i]["y"], scan[i]["z"] = (np.linalg.inv(lidar_to_world) @ np.append(point, 1.0))[:3]
    scan["timestamp"] = relative_times_us
    scan["intensity"] = 100
    scan["diode_index"] = 1
    return scan


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def write_entry(
    root: Path,
    entry_dir: str,
    entry_id: str,
    scan_indices: Sequence[int],
    keyframe_scan_index: int,
    image_times_us: Sequence[int] = (),
    objects: Optional[List[Dict]] = None,
    annotations: Optional[Dict[str, object]] = None,
    world_points: Optional[np.ndarray] = None,
    relative_times_us: Optional[np.ndarray] = None,
    write_lidar: bool = True,
    compensated: Optional[bool] = None,
) -> Dict:
    """Writes one frame, sequence or drive folder and returns its info (as in ``trainval-<subset>-<version>.json``).

    ``annotations`` holds the content of further annotation projects (``ego_road``, ``lane_markings``, ...) besides
    ``object_detection`` (``objects``). ``compensated`` is the ``is_compensated`` flag of the scans, by default as in
    ZOD: false in Frames (``single_frames/...``), true in Sequences and Drives.

    Scan ``k`` has the file-name time ``T0 + k * SCAN_PERIOD_US``; the ego motion has a pose at every scan time, every
    image time and the keyframe time, of an ego driving at 10 m/s.
    """
    folder = root / entry_dir
    keyframe_time_us = T0_US + keyframe_scan_index * SCAN_PERIOD_US + KEYFRAME_OFFSET_US
    scan_times_us = [T0_US + k * SCAN_PERIOD_US for k in scan_indices]
    ego_times_us = sorted(set(scan_times_us) | set(image_times_us) | {keyframe_time_us})
    _write_json(folder / "calibration.json", CALIBRATION)
    _write_json(
        folder / "ego_motion.json",
        {
            "poses": [constant_velocity_pose(t).tolist() for t in ego_times_us],
            "timestamps": [t / 1e6 for t in ego_times_us],
            "origin_lat_lon": [57.7, 11.9],
        },
    )
    _write_json(folder / "metadata.json", {"country_code": "SE", "road_type": "city", "time_of_day": "day"})
    projects = {"object_detection": objects or [], **(annotations or {})}
    for project, content in projects.items():
        _write_json(folder / "annotations" / f"{project}.json", content)

    if compensated is None:
        compensated = not entry_dir.startswith("single_frames")
    scan_paths = [f"{entry_dir}/lidar_velodyne/{entry_id}_india_{zod_time_str(t)}.npy" for t in scan_times_us]
    if world_points is None:
        world_points = np.array([[20.0, 5.0, 0.5], [-10.0, -3.0, 1.0], [5.0, 30.0, 2.0]])
    if relative_times_us is None:
        relative_times_us = np.linspace(-50_000, 50_000, len(world_points)).astype(np.int64)
    if write_lidar:
        (folder / "lidar_velodyne").mkdir(parents=True, exist_ok=True)
        for scan_time_us, scan_path in zip(scan_times_us, scan_paths):
            np.save(root / scan_path, make_scan(scan_time_us, world_points, relative_times_us, compensated))
    for time_us in image_times_us:
        path = folder / "camera_front_blur" / f"{entry_id}_india_{zod_time_str(time_us)}.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), np.full((IMAGE_HEIGHT, IMAGE_WIDTH, 3), 80, dtype=np.uint8))

    return {
        "id": entry_id,
        "keyframe_time": zod_time_str(keyframe_time_us),
        "calibration_path": f"{entry_dir}/calibration.json",
        "ego_motion_path": f"{entry_dir}/ego_motion.json",
        "metadata_path": f"{entry_dir}/metadata.json",
        "annotations": {
            project: {"filepath": f"{entry_dir}/annotations/{project}.json", "project": project} for project in projects
        },
        "oxts_path": f"{entry_dir}/oxts.hdf5",
        "vehicle_data_path": f"{entry_dir}/vehicle_data.hdf5",
        "lidar_frames": {
            "velodyne": [
                {"filepath": path, "time": zod_time_str(t), "is_compensated": compensated}
                for path, t in zip(scan_paths, scan_times_us)
            ]
        },
    }


def write_sequence(
    root: Path,
    sequence_id: str,
    objects: Optional[List[Dict]] = None,
    annotations: Optional[Dict[str, object]] = None,
    with_vehicle_data: bool = False,
    with_radar: bool = False,
) -> Dict:
    """Writes a sequence of 9 scans (keyframe scan 4) with 10 images at 10.1 Hz, one at the keyframe time, and, with
    ``with_vehicle_data`` (needs h5py), ``oxts.hdf5`` and ``vehicle_data.hdf5``, with ``with_radar`` the radar file;
    returns its info."""
    keyframe_time_us = T0_US + 4 * SCAN_PERIOD_US + KEYFRAME_OFFSET_US  # the time of an image, as in ZOD
    image_times_us = [keyframe_time_us + (k - 4) * CAMERA_PERIOD_US for k in range(10)]
    info = write_entry(root, f"sequences/{sequence_id}", sequence_id, range(9), 4, image_times_us, objects, annotations)
    if with_vehicle_data:
        _write_oxts(root / info["oxts_path"])
        _write_vehicle_data(root / info["vehicle_data_path"])
    if with_radar:
        radar_path = f"sequences/{sequence_id}/radar_front/{sequence_id}_india_FC_{zod_time_str(T0_US)}.npy"
        (root / radar_path).parent.mkdir(parents=True)
        np.save(root / radar_path, make_radar_file(RADAR_WORLD_POINTS))
        info["radar_frames"] = {"front": [{"filepath": radar_path, "time": zod_time_str(T0_US)}]}
    return info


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
RADAR_WORLD_POINTS = np.array([[40.0, 5.0, 1.0], [25.0, -3.0, 0.5]])


def radar_scan_times_us() -> np.ndarray:
    """Scans every 60 ms from 1 s before the first scan of the sequence to 1 s after its last (as the real files)."""
    return np.arange(T0_US - 1_000_000, T0_US + 8 * SCAN_PERIOD_US + 1_000_000, RADAR_PERIOD_US)


def make_radar_file(world_points: np.ndarray) -> np.ndarray:
    """A radar file measuring static world points in every scan (spherical coordinates of the radar frame, the range
    rate of an ego driving at 10 m/s), with the epoch nanosecond time stamp of the scan."""
    rows = []
    for scan_index, time_us in enumerate(radar_scan_times_us()):
        radar_to_world = constant_velocity_pose(int(time_us)) @ RADAR_TO_EGO
        for k, point in enumerate(world_points):
            q = (np.linalg.inv(radar_to_world) @ np.append(point, 1.0))[:3]
            r = float(np.linalg.norm(q))
            rows.append(
                (
                    scan_index,
                    int(time_us) * 1000,
                    r,
                    np.arctan2(q[1], q[0]),
                    np.arcsin(q[2] / r),
                    -10.0 * q[0] / r,
                    20.0 + k,
                    1,
                    0,
                    2 - k,
                )
            )
    return np.array(rows, dtype=RADAR_DTYPE)


OXTS_LEAP_SECONDS = 18
OXTS_GPS_EPOCH_S = datetime(1980, 1, 6, tzinfo=timezone.utc).timestamp()


def _write_oxts(path: Path) -> None:
    import h5py

    # 100 Hz from 0.2 s before the first scan to 0.4 s after the last one (the real files cover -5 s to +25 s).
    times_us = np.arange(T0_US - 200_000, T0_US + 8 * SCAN_PERIOD_US + 400_000, 10_000)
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
        file["velNorth"] = np.full(n, 6.0)
        file["velEast"] = np.full(n, 8.0)
        file["velDown"] = np.full(n, 0.1)


def _write_vehicle_data(path: Path) -> None:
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


def convert_with_log_writer(tmp_path: Path, info: Dict, async_conversion: bool) -> ArrowSceneAPI:
    """Writes the sequence of ``info`` (``trainval-sequences-mini.json`` under ``tmp_path / "zod"``) with the Arrow log
    writer (kedec lidar and radar, JPEG camera, inferred ego dynamics) and opens it with the scene API."""
    write_trainval(tmp_path / "zod", "sequences", "mini", [info], [], [])
    (log_parser,) = ZodParser(splits=["zod-sequences-mini_train"], zod_data_root=tmp_path / "zod").get_log_parsers()
    config = LogWriterConfig(
        async_conversion=async_conversion,
        camera_store_option="jpeg_binary",
        lidar_store_option="binary",
        lidar_codec="kedec",
        radar_store_option="binary",
        radar_codec="kedec",
        infer_ego_dynamics=True,
    )
    writer = ArrowLogWriter(
        config,
        logs_root=tmp_path / "logs",
        sensors_root=tmp_path / "sensors",
        sync_config=SyncConfig(reference_column="lidar.lidar_merged.timestamp_us"),
    )
    log_metadata = log_parser.get_log_metadata()
    assert writer.reset(log_metadata)
    if async_conversion:
        for modality in log_parser.iter_modalities_async():
            writer.write_async(modality)
    else:
        for modalities_sync in log_parser.iter_modalities_sync():
            writer.write_sync(modalities_sync)
    writer.close()
    return ArrowSceneAPI(tmp_path / "logs" / log_metadata.split / log_metadata.log_name)


def write_trainval(
    root: Path, subset: str, version: str, train: List[Dict], val: List[Dict], blacklisted: List[Dict]
) -> None:
    _write_json(root / f"trainval-{subset}-{version}.json", {"train": train, "val": val, "blacklisted": blacklisted})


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
