"""Tests of the Spindle lidar codec (extra "spindle"): the registry entry and the refusal of lidars that do not spin
need no package; the round trips run where spindle-lidar is installed (skipped otherwise; the first run compiles
Spindle's Numba functions, which takes about half a minute)."""

from __future__ import annotations

import sys
import warnings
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

TOP, FRONT = int(LidarID.LIDAR_TOP), int(LidarID.LIDAR_FRONT)
INTENSITY, IDS = LidarFeature.INTENSITY.serialize(), LidarFeature.IDS.serialize()
CHANNEL, TIMESTAMPS = LidarFeature.CHANNEL.serialize(), LidarFeature.TIMESTAMPS.serialize()
POSE = [0.8, 0.3, 1.7, 1.0, 0.0, 0.0, 0.0]  # The lidar in the ego frame: x, y, z, qw, qx, qy, qz.
BOUND = 0.02
# Every test codes a dataset of its own, so that no test reuses the configuration that another one fitted.
CONFIG = PointCloudCodecConfig(spindle_dataset="test-spindle-roundtrip")
SPINNING = LidarModel(model_name="Test 64", scan_pattern=LidarScanPattern.SPINNING)
RASTER = LidarModel(model_name="Test raster", scan_pattern=LidarScanPattern.RASTER)


def spinning_sweep(num_lasers: int = 64, firings: int = 1000, seed: int = 0):
    """A sweep of a spinning lidar in the ego frame, laser by laser: every laser one full turn over a wall around the
    car and the ground, with a few returns missing, the laser and the time of every point."""
    rng = np.random.default_rng(seed)
    azimuth = np.pi - 2 * np.pi * (np.arange(firings) + 0.5) / firings
    rows, lasers, times = [], [], []
    for laser, elevation in enumerate(np.radians(np.linspace(2.0, -24.8, num_lasers))):
        distance = 12 + 4 * np.sin(3 * azimuth) + rng.normal(0, 0.02, firings)  # Horizontal distance to the wall.
        if elevation < -0.01:
            distance = np.minimum(distance, POSE[2] / np.tan(-elevation))  # The ground.
        keep = rng.random(firings) > 0.03
        x, y, z = distance * np.cos(azimuth), distance * np.sin(azimuth), distance * np.tan(elevation)
        rows.append(np.column_stack([x, y, z])[keep])
        lasers.append(np.full(keep.sum(), laser))
        times.append(1_700_000_000_000_000 + 100 * np.flatnonzero(keep))
    xyz = (np.concatenate(rows) + POSE[:3]).astype(np.float32)
    features = {
        INTENSITY: rng.integers(0, 256, len(xyz)).astype(np.uint8),
        CHANNEL: np.concatenate(lasers).astype(np.uint8),
        TIMESTAMPS: np.concatenate(times).astype(np.int64),
        IDS: np.full(len(xyz), TOP, dtype=np.uint8),
    }
    return xyz, features


def test_registry_entry_needs_no_package():
    codec = get_point_cloud_codec("spindle")
    assert codec.modalities == {"lidar"} and codec.version == 1 and codec.uses_lidar_models
    assert detect_point_cloud_codec(b"SP3D\x03" + bytes(20)).name == "spindle"
    assert detect_point_cloud_codec(b"SPDL\x01" + bytes(20)).name == "spindle"


def test_codes_a_lidar_that_does_not_spin():
    """123D sends a lidar that does not spin on purpose (to keep the smaller of kedec and Spindle): Spindle codes it,
    on its grid without a fit (its lidar model does not spin), every point within the bound and in its order."""
    adapter = pytest.importorskip("spindle_lidar.py123d_codec")
    adapter._FITS.clear()
    rng = np.random.default_rng(9)
    xyz = np.column_stack([rng.uniform(8, 30, 5000), rng.uniform(-6, 6, 5000), rng.uniform(-1, 3, 5000)])
    xyz = xyz.astype(np.float32)
    features = {INTENSITY: rng.integers(0, 256, 5000).astype(np.uint8), IDS: np.full(5000, FRONT, dtype=np.uint8)}
    config = PointCloudCodecConfig(spindle_dataset="test-spindle-raster")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        blob = encode_point_cloud("spindle", xyz, features, config, {FRONT: POSE}, {FRONT: RASTER})
    decoded, decoded_features = decode_point_cloud(blob)
    assert np.linalg.norm(decoded.astype(np.float64) - xyz, axis=1).max() <= BOUND
    np.testing.assert_array_equal(decoded_features[IDS], features[IDS])
    if "spindle_grid_lidars" in adapter.SpindleCodecConfig.__dataclass_fields__:
        assert not any(key[0] == "test-spindle-raster" for key in adapter._FITS)


def test_old_blob_of_the_lidar_model_path_says_convert_again():
    assert detect_point_cloud_codec(b"SPLM\x01" + bytes(20)).name == "spindle"
    with pytest.raises(ValueError, match="Convert the log again"):
        decode_point_cloud(b"SPLM\x01" + bytes(20))


def test_needs_the_dataset_and_a_positive_bound():
    pytest.importorskip("spindle_lidar")
    xyz, features = spinning_sweep(firings=10)
    with pytest.raises(ValueError, match="spindle_dataset"):
        encode_point_cloud("spindle", xyz, features, PointCloudCodecConfig(), {TOP: POSE})
    with pytest.raises(AssertionError, match="spindle_bound_m"):
        PointCloudCodecConfig(spindle_bound_m=0.0)


def test_missing_package_says_how_to_install(monkeypatch):
    monkeypatch.setitem(sys.modules, "spindle_lidar", None)
    with pytest.raises(ImportError, match=r"py123d\[spindle\]"):
        encode_point_cloud("spindle", np.zeros((3, 3), np.float32), {}, CONFIG, {TOP: POSE})
    with pytest.raises(ImportError, match=r"py123d\[spindle\]"):
        decode_point_cloud(b"SP3D\x02" + bytes(20))


def test_roundtrip_keeps_the_order_and_every_feature():
    pytest.importorskip("spindle_lidar")
    xyz, features = spinning_sweep()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # Spindle says that it fits a configuration on this sweep.
        blob = encode_point_cloud("spindle", xyz, features, CONFIG, {TOP: POSE}, {TOP: SPINNING})
    decoded, decoded_features = decode_point_cloud(blob)
    assert decoded.shape == xyz.shape and decoded.dtype == np.float32
    assert np.linalg.norm(decoded.astype(np.float64) - xyz, axis=1).max() <= BOUND
    assert set(decoded_features) == set(features)
    for key in (IDS, CHANNEL, TIMESTAMPS):
        assert decoded_features[key].dtype == features[key].dtype
        np.testing.assert_array_equal(decoded_features[key], features[key])
    assert spearmanr(decoded_features[INTENSITY], features[INTENSITY]).statistic > 0.98  # Ranks kept, not values.
    assert 8 * len(blob) / len(xyz) < 16


def test_writer_sets_the_dataset_and_the_codec_metadata(tmp_path: Path):
    pytest.importorskip("spindle_lidar")
    from py123d.api.scene.arrow.modalities.arrow_lidar import ArrowLidarReader, ArrowLidarWriter
    from py123d.datatypes import Timestamp
    from py123d.datatypes.metadata.log_metadata import LogMetadata
    from py123d.datatypes.sensors.lidar import Lidar, LidarMergedMetadata, LidarMetadata
    from py123d.geometry.pose import PoseSE3

    top = LidarMetadata(lidar_name="top", lidar_id=LidarID.LIDAR_TOP, lidar_to_imu_se3=PoseSE3.from_list(POSE))
    metadata = LidarMergedMetadata(lidar_metadata_dict={LidarID.LIDAR_TOP: top})
    xyz, features = spinning_sweep(seed=1)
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
        log_metadata=LogMetadata(dataset="test-writer", split="test-writer_train", log_name="log_001", location=None),
        lidar_store_option="binary",
        lidar_codec="spindle",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        writer.write_modality(lidar)
    writer.close()

    table = pa.ipc.open_file(str(tmp_path / f"{metadata.modality_key}.arrow")).read_all()
    result = ArrowLidarReader.read_at_index(0, table, metadata, "test-writer")
    assert np.linalg.norm(result.point_cloud_3d.astype(np.float64) - xyz, axis=1).max() <= BOUND
    description = decode_codec_metadata(table.schema.metadata[CODEC_METADATA_KEY])
    assert description["codec"] == "spindle" and description["version"] == 1
    assert "spindle-lidar " in description["encoder"]
    assert description["options"] == {"spindle_bound_m": 0.02, "spindle_dataset": "test-writer"}
