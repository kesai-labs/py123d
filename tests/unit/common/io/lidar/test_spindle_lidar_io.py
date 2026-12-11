"""Tests of the Spindle lidar codec (extra "spindle"): the registry entry, and round trips where spindle-lidar is
installed (skipped otherwise; the first run compiles Spindle's Numba functions, which takes about half a minute)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
from scipy.stats import spearmanr

from py123d.common.io.lidar.point_cloud_codec_config import PointCloudCodecConfig
from py123d.common.io.lidar.point_cloud_codec_registry import (
    CODEC_METADATA_KEY,
    decode_codec_metadata,
    decode_point_cloud,
    detect_point_cloud_codec,
    encode_point_cloud,
    get_point_cloud_codec,
)
from py123d.datatypes.sensors.lidar import LidarFeature, LidarID, LidarModel, LidarScanPattern

TOP, DOWN = int(LidarID.LIDAR_TOP), int(LidarID.LIDAR_DOWN)
INTENSITY, IDS = LidarFeature.INTENSITY.serialize(), LidarFeature.IDS.serialize()
CHANNEL, TIMESTAMPS = LidarFeature.CHANNEL.serialize(), LidarFeature.TIMESTAMPS.serialize()
POSE = [0.8, 0.3, 1.7, 1.0, 0.0, 0.0, 0.0]  # The lidar in the ego frame: x, y, z, qw, qx, qy, qz.
POSE_DOWN = [0.8, 0.3, 1.5, 0.0, 1.0, 0.0, 0.0]  # A second lidar, upside down.
CONFIG = PointCloudCodecConfig(spindle_config="kitti360_hdl64e")
# A spinning lidar with 32 lasers whose numbers do not follow the elevation.
MODEL = LidarModel(
    model_name="Test 32",
    scan_pattern=LidarScanPattern.SPINNING,
    laser_elevations=np.radians(np.linspace(-25.0, 15.0, 32))[np.random.default_rng(7).permutation(32)],
)


def kitti_like_sweep(num_lasers: int = 64, firings: int = 2000, seed: int = 0):
    """A sweep of a spinning 64-laser lidar in the ego frame, laser by laser as KITTI-360 stores it: every laser one
    full turn over a wall around the car and the ground, with a few returns missing."""
    rng = np.random.default_rng(seed)
    azimuth = np.pi - 2 * np.pi * (np.arange(firings) + 0.5) / firings
    rows = []
    for elevation in np.radians(np.linspace(2.0, -24.8, num_lasers)):
        distance = 12 + 4 * np.sin(3 * azimuth) + rng.normal(0, 0.02, firings)  # Horizontal distance to the wall.
        if elevation < -0.01:
            distance = np.minimum(distance, POSE[2] / np.tan(-elevation))  # The ground.
        keep = rng.random(firings) > 0.03
        x, y, z = distance * np.cos(azimuth), distance * np.sin(azimuth), distance * np.tan(elevation)
        rows.append(np.column_stack([x, y, z])[keep])
    xyz = (np.concatenate(rows) + POSE[:3]).astype(np.float32)
    features = {
        INTENSITY: rng.integers(0, 256, len(xyz)).astype(np.uint8),
        IDS: np.full(len(xyz), TOP, dtype=np.uint8),
    }
    return xyz, features


def spinning_sweep(pose, lidar_id: int, firings: int = 900, seed: int = 0):
    """A sweep of MODEL in the ego frame, firing by firing: a wall around the car and the ground, a few returns
    missing, and the time of every firing in microseconds."""
    from py123d.geometry.pose import PoseSE3

    rng = np.random.default_rng(seed)
    elevation = np.tile(MODEL.laser_elevations, firings)
    laser = np.tile(np.arange(32), firings)
    firing = np.repeat(np.arange(firings), 32)
    azimuth = np.pi - 2 * np.pi * (firing + 0.5) / firings
    distance = 12 + 4 * np.sin(3 * azimuth) + rng.normal(0, 0.02, len(azimuth))  # Horizontal distance to the wall.
    ground = np.where(elevation < -0.01, 1.7 / np.tan(np.maximum(-elevation, 0.01)), np.inf)
    distance = np.minimum(distance, ground)
    local = np.column_stack([distance * np.cos(azimuth), distance * np.sin(azimuth), distance * np.tan(elevation)])
    keep = rng.random(len(local)) > 0.03
    matrix = PoseSE3.from_list(pose).transformation_matrix
    xyz = (local[keep] @ matrix[:3, :3].T + matrix[:3, 3]).astype(np.float32)
    features = {
        INTENSITY: rng.integers(0, 256, len(xyz)).astype(np.uint8),
        CHANNEL: laser[keep].astype(np.uint8),
        IDS: np.full(len(xyz), lidar_id, dtype=np.uint8),
        TIMESTAMPS: (1_700_000_000_000_000 + 111 * firing[keep]).astype(np.int64),
    }
    return xyz, features


def two_lidar_sweep():
    """Two lidars of MODEL with their points interleaved, a few points close to the top lidar, one point that is not
    finite, and a feature that Spindle does not know (the row of every point)."""
    top, down = spinning_sweep(POSE, TOP, seed=1), spinning_sweep(POSE_DOWN, DOWN, seed=2)
    rng = np.random.default_rng(3)
    near = (np.array(POSE[:3]) + rng.uniform(-0.5, 0.5, (40, 3))).astype(np.float32)
    odd = {INTENSITY: 5, CHANNEL: 3, IDS: TOP, TIMESTAMPS: 1_700_000_000_000_000}
    xyz = np.concatenate([top[0], down[0], near, np.full((1, 3), np.nan, dtype=np.float32)])
    features = {
        key: np.concatenate([top[1][key], down[1][key], np.full(41, odd[key], dtype=top[1][key].dtype)]) for key in odd
    }
    order = rng.permutation(len(xyz))
    xyz, features = xyz[order], {key: values[order] for key, values in features.items()}
    features["row"] = np.arange(len(xyz), dtype=np.uint32)
    return xyz, features


def test_registry_entry_needs_no_package():
    codec = get_point_cloud_codec("spindle")
    assert codec.modalities == {"lidar"} and codec.version == 1
    assert detect_point_cloud_codec(b"SP3D\x02" + bytes(20)).name == "spindle"
    assert detect_point_cloud_codec(b"SPLM\x01" + bytes(20)).name == "spindle"


def test_needs_a_lidar_model_or_a_named_configuration():
    pytest.importorskip("spindle_lidar")
    xyz, features = spinning_sweep(POSE, TOP, firings=10)
    with pytest.raises(ValueError, match="LidarModel"):
        encode_point_cloud("spindle", xyz, features, PointCloudCodecConfig(), {TOP: POSE})
    raster = LidarModel(model_name="Raster", scan_pattern=LidarScanPattern.RASTER)
    with pytest.raises(ValueError, match="LidarModel"):
        encode_point_cloud("spindle", xyz, features, PointCloudCodecConfig(), {TOP: POSE}, {TOP: raster})
    with pytest.raises(ValueError, match="channel"):
        encode_point_cloud("spindle", xyz, {IDS: features[IDS]}, PointCloudCodecConfig(), {TOP: POSE}, {TOP: MODEL})
    with pytest.raises(ValueError, match="spindle_config"):
        encode_point_cloud("spindle", xyz, features, PointCloudCodecConfig(spindle_config="unknown"), {TOP: POSE})
    with pytest.raises(AssertionError, match="spindle_bound_m"):
        PointCloudCodecConfig(spindle_bound_m=0.0)


def test_lidar_model_roundtrip_keeps_every_point_within_the_bound():
    pytest.importorskip("spindle_lidar")
    xyz, features = two_lidar_sweep()
    config = PointCloudCodecConfig()
    blob = encode_point_cloud("spindle", xyz, features, config, {TOP: POSE, DOWN: POSE_DOWN}, {TOP: MODEL, DOWN: MODEL})
    decoded, decoded_features = decode_point_cloud(blob)
    assert decoded.shape == xyz.shape and decoded.dtype == np.float32
    assert list(decoded_features) == list(features)

    # The order is not kept: the feature "row" pairs every decoded point with its original.
    row = decoded_features["row"].astype(np.int64)
    np.testing.assert_array_equal(np.sort(row), np.arange(len(xyz)))
    finite = np.isfinite(xyz[row]).all(axis=1)
    assert finite.sum() == len(xyz) - 1 and not np.isfinite(decoded[~finite]).any()
    error = np.linalg.norm(decoded[finite].astype(np.float64) - xyz[row][finite], axis=1)
    assert error.max() <= config.spindle_bound_m
    for key in (IDS, CHANNEL, TIMESTAMPS):
        assert decoded_features[key].dtype == features[key].dtype
        np.testing.assert_array_equal(decoded_features[key], features[key][row])
    assert spearmanr(decoded_features[INTENSITY], features[INTENSITY][row]).statistic > 0.98

    # The size without the row of every point (random intensity included).
    del features["row"]
    blob = encode_point_cloud("spindle", xyz, features, config, {TOP: POSE, DOWN: POSE_DOWN}, {TOP: MODEL, DOWN: MODEL})
    assert 8 * len(blob) / len(xyz) < 16


def test_lidar_model_roundtrip_of_a_single_lidar_without_ids_and_an_empty_sweep():
    pytest.importorskip("spindle_lidar")
    xyz, features = spinning_sweep(POSE, TOP)
    features = {key: values for key, values in features.items() if key != IDS}
    decoded, decoded_features = decode_point_cloud(
        encode_point_cloud("spindle", xyz, features, PointCloudCodecConfig(), {TOP: POSE}, {TOP: MODEL})
    )
    assert list(decoded_features) == list(features) and len(decoded) == len(xyz)
    np.testing.assert_array_equal(np.sort(decoded_features[TIMESTAMPS]), np.sort(features[TIMESTAMPS]))

    empty = {key: values[:0] for key, values in features.items()}
    decoded, decoded_features = decode_point_cloud(
        encode_point_cloud("spindle", xyz[:0], empty, PointCloudCodecConfig(), {TOP: POSE}, {TOP: MODEL})
    )
    assert decoded.shape == (0, 3) and all(len(values) == 0 for values in decoded_features.values())


def test_missing_package_says_how_to_install(monkeypatch):
    monkeypatch.setitem(sys.modules, "spindle_lidar", None)
    with pytest.raises(ImportError, match=r"py123d\[spindle\]"):
        encode_point_cloud("spindle", np.zeros((3, 3), np.float32), {}, CONFIG, {TOP: POSE})
    with pytest.raises(ImportError, match=r"py123d\[spindle\]"):
        decode_point_cloud(b"SP3D\x02" + bytes(20))
    with pytest.raises(ImportError, match=r"py123d\[spindle\]"):
        encode_point_cloud("spindle", np.zeros((3, 3), np.float32), {}, PointCloudCodecConfig(), {TOP: POSE})


def test_roundtrip_within_bound():
    pytest.importorskip("spindle_lidar")
    xyz, features = kitti_like_sweep()
    blob = encode_point_cloud("spindle", xyz, features, CONFIG, {TOP: POSE})
    decoded, decoded_features = decode_point_cloud(blob)
    assert decoded.shape == xyz.shape and decoded.dtype == np.float32
    assert np.linalg.norm(decoded.astype(np.float64) - xyz, axis=1).max() <= CONFIG.spindle_bound_m
    np.testing.assert_array_equal(decoded_features[IDS], features[IDS])
    assert spearmanr(decoded_features[INTENSITY], features[INTENSITY]).statistic > 0.98  # Ranks kept, not values.
    assert 8 * len(blob) / len(xyz) < 16


def test_writer_roundtrip_and_codec_metadata(tmp_path: Path):
    pytest.importorskip("spindle_lidar")
    from py123d.api.scene.arrow.modalities.arrow_lidar import ArrowLidarReader, ArrowLidarWriter
    from py123d.datatypes import Timestamp
    from py123d.datatypes.metadata.log_metadata import LogMetadata
    from py123d.datatypes.sensors.lidar import Lidar, LidarMergedMetadata, LidarMetadata
    from py123d.geometry.pose import PoseSE3

    top = LidarMetadata(lidar_name="top", lidar_id=LidarID.LIDAR_TOP, lidar_to_imu_se3=PoseSE3.from_list(POSE))
    metadata = LidarMergedMetadata(lidar_metadata_dict={LidarID.LIDAR_TOP: top})
    xyz, features = kitti_like_sweep(seed=1)
    lidar = Lidar(
        timestamp=Timestamp.from_us(0),
        timestamp_end=Timestamp.from_us(100_000),
        metadata=metadata,
        point_cloud_3d=xyz,
        point_cloud_features=features,
    )
    writer = ArrowLidarWriter(
        log_dir=tmp_path,
        metadata=metadata,
        log_metadata=LogMetadata(dataset="test-dataset", split="test-dataset_train", log_name="log_001", location=None),
        lidar_store_option="binary",
        lidar_codec="spindle",
        lidar_codec_config=CONFIG,
    )
    writer.write_modality(lidar)
    writer.close()

    table = pa.ipc.open_file(str(tmp_path / f"{metadata.modality_key}.arrow")).read_all()
    result = ArrowLidarReader.read_at_index(0, table, metadata, "test-dataset")
    assert np.linalg.norm(result.point_cloud_3d.astype(np.float64) - xyz, axis=1).max() <= CONFIG.spindle_bound_m
    description = decode_codec_metadata(table.schema.metadata[CODEC_METADATA_KEY])
    assert description["codec"] == "spindle" and description["version"] == 1
    assert "spindle-lidar " in description["encoder"]
    assert description["options"] == {"spindle_bound_m": 0.02, "spindle_config": "kitti360_hdl64e"}


def test_writer_passes_the_lidar_model(tmp_path: Path):
    pytest.importorskip("spindle_lidar")
    from scipy.spatial import cKDTree

    from py123d.api.scene.arrow.modalities.arrow_lidar import ArrowLidarReader, ArrowLidarWriter
    from py123d.datatypes import Timestamp
    from py123d.datatypes.metadata.log_metadata import LogMetadata
    from py123d.datatypes.sensors.lidar import Lidar, LidarMergedMetadata, LidarMetadata
    from py123d.geometry.pose import PoseSE3

    top = LidarMetadata(
        lidar_name="top", lidar_id=LidarID.LIDAR_TOP, lidar_to_imu_se3=PoseSE3.from_list(POSE), lidar_model=MODEL
    )
    metadata = LidarMergedMetadata(lidar_metadata_dict={LidarID.LIDAR_TOP: top})
    xyz, features = spinning_sweep(POSE, TOP, seed=4)
    lidar = Lidar(
        timestamp=Timestamp.from_us(0),
        timestamp_end=Timestamp.from_us(100_000),
        metadata=metadata,
        point_cloud_3d=xyz,
        point_cloud_features=features,
    )
    writer = ArrowLidarWriter(
        log_dir=tmp_path,
        metadata=metadata,
        log_metadata=LogMetadata(dataset="test-dataset", split="test-dataset_train", log_name="log_001", location=None),
        lidar_store_option="binary",
        lidar_codec="spindle",
    )
    writer.write_modality(lidar)
    writer.close()

    table = pa.ipc.open_file(str(tmp_path / f"{metadata.modality_key}.arrow")).read_all()
    result = ArrowLidarReader.read_at_index(0, table, metadata, "test-dataset")
    assert len(result.point_cloud_3d) == len(xyz)
    distance, _ = cKDTree(xyz.astype(np.float64)).query(result.point_cloud_3d.astype(np.float64))
    assert distance.max() <= 0.02
    description = decode_codec_metadata(table.schema.metadata[CODEC_METADATA_KEY])
    assert description["options"] == {"spindle_bound_m": 0.02, "spindle_config": ""}
