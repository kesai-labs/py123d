"""The lidar loaders of the parsers that have no test of their own, on a few points written in the format of the
dataset: the columns, units, dtypes and lidar ids that come out. Every feature has the dtype of
:data:`~py123d.datatypes.sensors.lidar.LIDAR_FEATURE_DTYPES`, which the codecs keep.

The loaders of Griffin, KITScenes, NCore, nuReasoning, PhysicalAI-AV, ROADWork4D, TruckDrive, Waymo and ZOD are tested
in the folders and files of these datasets."""

import gzip
import json
import pickle

import numpy as np
import pandas as pd

from py123d.datatypes.sensors.lidar import LIDAR_FEATURE_DTYPES, LidarFeature, LidarID, LidarMetadata
from py123d.geometry import PoseSE3

IDS = LidarFeature.IDS.serialize()
INTENSITY = LidarFeature.INTENSITY.serialize()
CHANNEL = LidarFeature.CHANNEL.serialize()
TIMESTAMPS = LidarFeature.TIMESTAMPS.serialize()
POSE = PoseSE3(x=0.9, y=0.1, z=1.8, qw=np.cos(np.pi / 4), qx=0.0, qy=0.0, qz=np.sin(np.pi / 4))  # Yaw 90 degrees.


def _check_dtypes(xyz: np.ndarray, features: dict) -> None:
    """The points are (N, 3) and every feature has N values in the dtype of its LidarFeature."""
    assert xyz.ndim == 2 and xyz.shape[1] == 3
    for key, values in features.items():
        assert len(values) == len(xyz), key
        assert values.dtype == LIDAR_FEATURE_DTYPES[LidarFeature.deserialize(key)], key


def _in_ego_frame(points: np.ndarray, pose: PoseSE3) -> np.ndarray:
    matrix = pose.transformation_matrix
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def test_av2(tmp_path):
    from py123d.parser.av2.av2_sensor_io import load_av2_sensor_point_cloud_data_from_path

    path = tmp_path / "315969629959999000.feather"
    pd.DataFrame(
        {
            "x": np.array([1.0, 2.0, 3.0], dtype=np.float32),
            "y": np.zeros(3, dtype=np.float32),
            "z": np.zeros(3, dtype=np.float32),
            "intensity": np.array([0, 17, 255], dtype=np.uint8),
            "laser_number": np.array([0, 31, 63], dtype=np.uint8),
            "offset_ns": np.array([0, 1999, 99_000_000], dtype=np.int32),
        }
    ).to_feather(path)
    xyz, features = load_av2_sensor_point_cloud_data_from_path(path)
    _check_dtypes(xyz, features)
    np.testing.assert_allclose(xyz[:, 0], [1, 2, 3])  # The files hold the points of both lidars in the ego frame.
    assert features[IDS].tolist() == [int(LidarID.LIDAR_TOP)] * 2 + [int(LidarID.LIDAR_DOWN)]
    assert features[CHANNEL].tolist() == [0, 31, 31]  # The laser of each lidar.
    assert features[INTENSITY].tolist() == [0, 17, 255]
    # The sweep time of the file name (ns) plus the offset, in microseconds.
    assert features[TIMESTAMPS].tolist() == [315969629959999, 315969629960000, 315969630058999]


def test_kitti360(tmp_path):
    from py123d.parser.kitti360.kitti360_sensor_io import load_kitti360_point_cloud_data_from_path

    points = np.array([[10.0, 0.0, 0.0, 0.0], [0.0, 5.0, -1.0, 0.5], [1.0, 1.0, 1.0, 1.0]], dtype=np.float32)
    path = tmp_path / "0000000000.bin"
    points.tofile(path)
    metadata = {LidarID.LIDAR_TOP: LidarMetadata("velodyne", LidarID.LIDAR_TOP, POSE)}
    xyz, features = load_kitti360_point_cloud_data_from_path(path, metadata)
    _check_dtypes(xyz, features)
    assert xyz.dtype == np.float32
    np.testing.assert_allclose(xyz, _in_ego_frame(points[:, :3], POSE), atol=1e-5)
    assert features[INTENSITY].tolist() == [0, 127, 255]  # The reflectance in [0, 1] times 255.
    assert features[IDS].tolist() == [int(LidarID.LIDAR_TOP)] * 3
    # A missing file gives an empty sweep.
    xyz, features = load_kitti360_point_cloud_data_from_path(tmp_path / "missing.bin", metadata)
    assert xyz.shape == (0, 3) and features == {}


def test_once(tmp_path):
    from py123d.parser.once.once_sensor_io import load_once_point_cloud_data_from_path

    # x left, y backward, z up in the ONCE lidar frame.
    points = np.array([[1.0, -10.0, 0.5, 3.0], [-2.0, 0.0, 0.0, 300.0], [0.0, 0.0, 0.0, -1.0]], dtype=np.float32)
    path = tmp_path / "1616100800400.bin"
    points.tofile(path)
    xyz, features = load_once_point_cloud_data_from_path(path)
    _check_dtypes(xyz, features)
    assert xyz.dtype == np.float32
    np.testing.assert_allclose(xyz, [[10.0, 1.0, 0.5], [0.0, -2.0, 0.0], [0.0, 0.0, 0.0]])  # ISO 8855: x forward.
    assert features[INTENSITY].tolist() == [3, 255, 0]  # Clipped to [0, 255].
    assert features[IDS].tolist() == [int(LidarID.LIDAR_TOP)] * 3


def test_nuscenes(tmp_path):
    from py123d.parser.nuscenes.nuscenes_sensor_io import load_nuscenes_point_cloud_data_from_path

    points = np.array([[10.0, 0.0, 0.0, 0.0, 0.0], [0.0, 5.0, -1.0, 37.0, 31.0]], dtype=np.float32)
    path = tmp_path / "sweep.pcd.bin"
    points.tofile(path)
    lidarseg = tmp_path / "token_lidarseg.bin"
    np.array([24, 17], dtype=np.uint8).tofile(lidarseg)
    panoptic = tmp_path / "token_panoptic.npz"
    np.savez(panoptic, data=np.array([24000, 17003], dtype=np.uint16))
    metadata = {LidarID.LIDAR_TOP: LidarMetadata("LIDAR_TOP", LidarID.LIDAR_TOP, POSE)}

    xyz, features = load_nuscenes_point_cloud_data_from_path(path, metadata)
    _check_dtypes(xyz, features)
    np.testing.assert_allclose(xyz, _in_ego_frame(points[:, :3], POSE), atol=1e-5)
    assert features[INTENSITY].tolist() == [0, 37]
    assert features[CHANNEL].tolist() == [0, 31]
    assert features[IDS].tolist() == [int(LidarID.LIDAR_TOP)] * 2
    assert set(features) == {INTENSITY, CHANNEL, IDS}

    _, features = load_nuscenes_point_cloud_data_from_path(path, metadata, lidarseg, panoptic)
    _check_dtypes(xyz, features)
    assert features[LidarFeature.SEMANTIC.serialize()].tolist() == [24, 17]
    assert features[LidarFeature.INSTANCE.serialize()].tolist() == [0, 3]


def _write_pcd(path, fields, values):
    """A binary PCD file; ``fields`` holds (name, numpy dtype, size, type) per field."""
    count = len(values[fields[0][0]])
    records = np.zeros(count, dtype=[(name, dtype) for name, dtype, _, _ in fields])
    for name in records.dtype.names:
        records[name] = values[name]
    header = (
        "# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\n"
        f"FIELDS {' '.join(f[0] for f in fields)}\n"
        f"SIZE {' '.join(str(f[2]) for f in fields)}\n"
        f"TYPE {' '.join(f[3] for f in fields)}\n"
        f"COUNT {' '.join('1' for _ in fields)}\n"
        f"WIDTH {count}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {count}\nDATA binary\n"
    )
    path.write_bytes(header.encode("ascii") + records.tobytes())


def test_nuplan(tmp_path):
    from py123d.parser.nuplan.nuplan_sensor_io import load_nuplan_point_cloud_data_from_path
    from py123d.parser.nuplan.utils.nuplan_constants import NUPLAN_LIDAR_DICT

    fields = [
        ("x", "<f4", 4, "F"),
        ("y", "<f4", 4, "F"),
        ("z", "<f4", 4, "F"),
        ("intensity", "<f4", 4, "F"),
        ("ring", "<f4", 4, "F"),
        ("lidar_info", "<f4", 4, "F"),
    ]
    lidar_info = sorted(NUPLAN_LIDAR_DICT)
    path = tmp_path / "sweep.pcd"
    _write_pcd(
        path,
        fields,
        {
            "x": np.arange(len(lidar_info)) + 1.0,
            "y": np.zeros(len(lidar_info)),
            "z": np.zeros(len(lidar_info)),
            "intensity": np.linspace(0, 255, len(lidar_info)),
            "ring": np.arange(len(lidar_info)) * 9,
            "lidar_info": lidar_info,
        },
    )
    xyz, features = load_nuplan_point_cloud_data_from_path(path)
    _check_dtypes(xyz, features)
    assert xyz.dtype == np.float32
    np.testing.assert_allclose(xyz[:, 0], np.arange(len(lidar_info)) + 1.0)
    assert features[IDS].tolist() == [int(NUPLAN_LIDAR_DICT[info]) for info in lidar_info]
    assert features[CHANNEL].tolist() == (np.arange(len(lidar_info)) * 9).tolist()
    assert features[INTENSITY][-1] == 255


def test_pandaset(tmp_path):
    from py123d.geometry.transform import abs_to_rel_points_3d_array
    from py123d.parser.pandaset.pandaset_sensor_io import load_pandaset_point_cloud_data_from_path
    from py123d.parser.pandaset.utils.pandaset_constants import PANDASET_CAMERA_EXTRINSICS
    from py123d.parser.pandaset.utils.pandaset_utils import (
        compute_global_main_lidar_from_camera,
        global_main_lidar_to_global_imu,
        pandaset_pose_dict_to_pose_se3,
    )

    log = tmp_path / "001"
    (log / "lidar").mkdir(parents=True)
    (log / "camera" / "front_camera").mkdir(parents=True)
    camera_pose = {"position": {"x": 100.0, "y": -50.0, "z": 2.0}, "heading": {"w": 0.9, "x": 0.0, "y": 0.0, "z": 0.43}}
    (log / "camera" / "front_camera" / "poses.json").write_text(json.dumps([camera_pose] * 2))
    frame = pd.DataFrame(
        {
            "x": [110.0, 95.0, 101.0],
            "y": [-48.0, -52.0, -50.0],
            "z": [1.0, 0.5, 3.0],
            "i": [0.0, 128.0, 255.0],
            "t": [1557540000.000001, 1557540000.05, 1557540000.099999],
            "d": [0, 0, 1],
        }
    )
    with gzip.open(log / "lidar" / "01.pkl.gz", "wb") as file:
        pickle.dump(frame, file)
    xyz, features = load_pandaset_point_cloud_data_from_path(log / "lidar" / "01.pkl.gz")
    _check_dtypes(xyz, features)
    assert xyz.dtype == np.float32
    # The points are in world coordinates; the ego pose comes from the front camera pose and its extrinsic.
    lidar = compute_global_main_lidar_from_camera(
        pandaset_pose_dict_to_pose_se3(camera_pose), PANDASET_CAMERA_EXTRINSICS["front_camera"]
    )
    expected = abs_to_rel_points_3d_array(global_main_lidar_to_global_imu(lidar), frame[["x", "y", "z"]].to_numpy())
    np.testing.assert_allclose(xyz, expected, atol=1e-4)
    assert features[IDS].tolist() == [int(LidarID.LIDAR_TOP)] * 2 + [int(LidarID.LIDAR_FRONT)]
    assert features[INTENSITY].tolist() == [0, 128, 255]
    # The time in absolute seconds, in microseconds.
    np.testing.assert_allclose(features[TIMESTAMPS], [1557540000000001, 1557540000050000, 1557540000099999], atol=1)
    assert LidarFeature.SEMANTIC.serialize() not in features  # Only some logs have 3D labels.


def test_roadwork4d_lidar_model_does_not_spin():
    from py123d.common.io.lidar.per_lidar_codec import is_spinning, lidar_codec_of
    from py123d.datatypes.sensors.lidar import LidarModel, LidarScanPattern

    metadata = LidarMetadata(
        "depth_pseudo_lidar",
        LidarID.LIDAR_FRONT,
        lidar_model=LidarModel("pseudo lidar from camera depth", LidarScanPattern.UNKNOWN),
    )
    assert not is_spinning(metadata.lidar_model)
    assert lidar_codec_of(metadata, "kedec", "spindle", None, "smallest") == "smallest"
