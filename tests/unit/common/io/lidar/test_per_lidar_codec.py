"""Tests of the codec per lidar: which codec each lidar uses, the per-lidar blob of a merged sweep, the lidar writer
and reader with lidars of different codecs, and logs written before (one codec for all lidars)."""

from __future__ import annotations

import warnings
from pathlib import Path

import msgpack
import numpy as np
import pyarrow as pa
import pytest

from py123d.common.io.lidar.per_lidar_codec import (
    SMALLEST,
    encode_point_cloud_per_lidar,
    is_per_lidar_binary,
    lidar_codec_of,
)
from py123d.common.io.lidar.point_cloud_codec_registry import (
    CODEC_METADATA_KEY,
    decode_codec_metadata,
    decode_point_cloud,
    detect_point_cloud_codec,
    encode_point_cloud,
    point_cloud_codec_names,
)
from py123d.datatypes import Timestamp
from py123d.datatypes.metadata.log_metadata import LogMetadata
from py123d.datatypes.sensors.lidar import (
    Lidar,
    LidarFeature,
    LidarID,
    LidarMergedMetadata,
    LidarMetadata,
    LidarModel,
    LidarScanPattern,
)
from py123d.geometry.pose import PoseSE3

TOP, FRONT = int(LidarID.LIDAR_TOP), int(LidarID.LIDAR_FRONT)
INTENSITY, IDS = LidarFeature.INTENSITY.serialize(), LidarFeature.IDS.serialize()
CHANNEL, TIMESTAMPS = LidarFeature.CHANNEL.serialize(), LidarFeature.TIMESTAMPS.serialize()
POSES = {TOP: [0.8, 0.3, 1.7, 1.0, 0.0, 0.0, 0.0], FRONT: [3.5, 0.0, 0.6, 1.0, 0.0, 0.0, 0.0]}
SPINNING = LidarModel(model_name="Test 64", scan_pattern=LidarScanPattern.SPINNING)
RASTER = LidarModel(model_name="Test raster", scan_pattern=LidarScanPattern.RASTER)


def metadata_of(lidar_id: LidarID, model=None, name: str = "") -> LidarMetadata:
    return LidarMetadata(
        lidar_name=name or lidar_id.name.lower(),
        lidar_id=lidar_id,
        lidar_to_imu_se3=PoseSE3.from_list(POSES.get(int(lidar_id), [0, 0, 0, 1, 0, 0, 0])),
        lidar_model=model,
    )


def raster_points(num_points: int = 3000, seed: int = 5):
    """Points of a lidar that does not spin: a patch of a wall in front of the car."""
    rng = np.random.default_rng(seed)
    xyz = np.column_stack(
        [rng.uniform(8, 30, num_points), rng.uniform(-6, 6, num_points), rng.uniform(-1, 3, num_points)]
    ).astype(np.float32)
    return xyz


def mixed_sweep(spinning_xyz=None, spinning_features=None, seed: int = 0):
    """A merged sweep of a spinning top lidar and a raster front lidar, their points interleaved in blocks."""
    rng = np.random.default_rng(seed)
    if spinning_xyz is None:
        spinning_xyz = rng.normal(0, 10, (4000, 3)).astype(np.float32)
        spinning_features = {
            INTENSITY: rng.integers(0, 256, 4000).astype(np.uint8),
            CHANNEL: (np.arange(4000) % 32).astype(np.uint8),
            TIMESTAMPS: 1_700_000_000_000_000 + np.arange(4000, dtype=np.int64),
            IDS: np.full(4000, TOP, dtype=np.uint8),
        }
    front = raster_points(seed=seed + 1)
    front_features = {
        INTENSITY: rng.integers(0, 256, len(front)).astype(np.uint8),
        CHANNEL: (np.arange(len(front)) % 16).astype(np.uint8),
        TIMESTAMPS: 1_700_000_000_000_000 + np.arange(len(front), dtype=np.int64),
        IDS: np.full(len(front), FRONT, dtype=np.uint8),
    }
    # Blocks of the two lidars in turn, as some datasets interleave their lidars.
    num_top = len(spinning_xyz)
    owner = np.r_[np.zeros(num_top, dtype=int), np.ones(len(front), dtype=int)]
    block = np.r_[np.arange(num_top) // 700, np.arange(len(front)) // 500]
    order = np.lexsort([np.arange(len(owner)), owner, block])
    xyz = np.concatenate([spinning_xyz, front])[order]
    features = {key: np.concatenate([spinning_features[key], front_features[key]])[order] for key in spinning_features}
    features["row"] = np.arange(len(xyz), dtype=np.uint32)  # A feature that no codec knows.
    return xyz, features


def test_lidar_codec_of():
    spinning, raster = metadata_of(LidarID.LIDAR_TOP, SPINNING), metadata_of(LidarID.LIDAR_FRONT, RASTER)
    unknown = metadata_of(LidarID.LIDAR_BACK)
    assert lidar_codec_of(spinning, "kedec", "spindle") == "spindle"
    assert lidar_codec_of(raster, "kedec", "spindle") == "kedec"
    assert lidar_codec_of(unknown, "kedec", "spindle") == "kedec"  # No lidar model: the default codec.
    assert lidar_codec_of(spinning, "kedec") == "kedec"  # No codec for spinning lidars.
    assert lidar_codec_of(unknown, "kedec", "spindle", {"LIDAR_BACK": "spindle"}) == "spindle"  # By LidarID.
    assert lidar_codec_of(spinning, "kedec", "spindle", {"lidar_top": "laz"}) == "laz"  # By lidar name, first.
    assert lidar_codec_of(raster, "kedec", "spindle", None, "smallest") == "smallest"
    assert lidar_codec_of(unknown, "kedec", "spindle", None, "smallest") == "smallest"  # No lidar model either.
    assert lidar_codec_of(spinning, "kedec", "spindle", None, "smallest") == "spindle"
    # A spinning lidar without a codec for spinning lidars uses the default codec, not the one of the other lidars.
    assert lidar_codec_of(spinning, "laz", None, None, "draco") == "laz"
    assert lidar_codec_of(raster, "laz", None, None, "draco") == "draco"


def test_registry_reads_but_never_picks_the_per_lidar_blob():
    assert "per_lidar" not in point_cloud_codec_names("lidar") and "per_lidar" not in point_cloud_codec_names("radar")
    assert detect_point_cloud_codec(b"PL3D\x01" + bytes(20)).name == "per_lidar"
    with pytest.raises(ValueError, match="cannot be chosen"):
        encode_point_cloud("per_lidar", np.zeros((1, 3), np.float32))


def test_roundtrip_puts_every_row_back():
    xyz, features = mixed_sweep()
    codecs = {TOP: "ipc_zstd", FRONT: "draco"}
    blob = encode_point_cloud_per_lidar(xyz, features, codecs, "ipc_zstd", sensor_poses=POSES)
    assert is_per_lidar_binary(blob)
    decoded, decoded_features = decode_point_cloud(blob)
    assert list(decoded_features) == list(features)
    np.testing.assert_array_equal(decoded_features["row"], features["row"])  # Every row at its place.
    for key, values in features.items():
        assert decoded_features[key].dtype == values.dtype
        np.testing.assert_array_equal(decoded_features[key], values)
    top = features[IDS] == TOP
    np.testing.assert_array_equal(decoded[top], xyz[top])  # IPC is lossless.
    assert np.abs(decoded[~top] - xyz[~top]).max() < 0.01  # Draco within its quantization.


def test_kedec_part_keeps_its_rows():
    """kedec does not keep the order of its points: its rows come back in the order kedec gives, the rows of the other
    lidar at their places."""
    xyz, features = mixed_sweep()
    blob = encode_point_cloud_per_lidar(xyz, features, {TOP: "ipc_zstd", FRONT: "kedec"}, "kedec", sensor_poses=POSES)
    decoded, decoded_features = decode_point_cloud(blob)
    top = features[IDS] == TOP
    np.testing.assert_array_equal(decoded[top], xyz[top])
    np.testing.assert_array_equal(decoded_features["row"][top], features["row"][top])
    np.testing.assert_array_equal(decoded_features[IDS], features[IDS])  # The lidar of every row is kept.
    rows = decoded_features["row"][~top].astype(np.int64)
    np.testing.assert_array_equal(np.sort(rows), np.flatnonzero(~top))
    assert np.linalg.norm(decoded[~top].astype(np.float64) - xyz[rows], axis=1).max() <= 0.02 + 1e-6


def test_rows_that_are_not_finite_are_kept():
    """kedec drops points that are not finite. In a per-lidar blob such rows go to an extra lossless part, so the blob
    still decodes, with every row."""
    xyz, features = mixed_sweep()
    nan_rows = np.flatnonzero(features[IDS] == TOP)[[3, 400, 1500]]
    xyz[nan_rows] = np.nan
    blob = encode_point_cloud_per_lidar(xyz, features, {TOP: "kedec", FRONT: "laz"}, "kedec", sensor_poses=POSES)
    decoded, decoded_features = decode_point_cloud(blob)
    assert len(decoded) == len(xyz)
    np.testing.assert_array_equal(decoded_features[IDS], features[IDS])
    # The rows that are not finite come back at their places, with their features.
    assert np.isnan(decoded[nan_rows]).all()
    np.testing.assert_array_equal(decoded_features["row"][nan_rows], features["row"][nan_rows])
    np.testing.assert_array_equal(np.sort(decoded_features["row"]), features["row"])


def test_one_codec_gives_the_plain_blob():
    xyz, features = mixed_sweep()
    top = features[IDS] == TOP
    only_top = {key: values[top] for key, values in features.items()}
    codecs = {TOP: "ipc_zstd", FRONT: "draco"}
    blob = encode_point_cloud_per_lidar(xyz[top], only_top, codecs, "draco", sensor_poses=POSES)
    assert blob == encode_point_cloud("ipc_zstd", xyz[top], only_top, sensor_poses=POSES)
    # Without the feature ids the lidars are not known: the default codec.
    without_ids = {key: values for key, values in features.items() if key != IDS}
    blob = encode_point_cloud_per_lidar(xyz, without_ids, codecs, "ipc_lz4", sensor_poses=POSES)
    assert blob == encode_point_cloud("ipc_lz4", xyz, without_ids, sensor_poses=POSES)
    # An empty sweep.
    empty = {key: values[:0] for key, values in features.items()}
    decoded, _ = decode_point_cloud(encode_point_cloud_per_lidar(xyz[:0], empty, codecs, "ipc_zstd"))
    assert decoded.shape == (0, 3)


def test_smallest_keeps_the_smaller_blob_per_lidar():
    """Every lidar of "smallest" is coded with every candidate and keeps its smallest blob, lidar by lidar."""
    xyz, features = mixed_sweep()
    top = features[IDS] == TOP
    codecs = {TOP: SMALLEST, FRONT: SMALLEST}
    blob = encode_point_cloud_per_lidar(xyz, features, codecs, "ipc", sensor_poses=POSES, candidates=("ipc", "kedec"))
    head = msgpack.unpackb(blob[5:], raw=False)
    assert [part["ids"] for part in head["parts"]] == [[TOP], [FRONT]]  # One part per lidar.
    for part, rows in zip(head["parts"], (top, ~top)):
        values = {key: value[rows] for key, value in features.items()}
        sizes = {
            name: len(encode_point_cloud(name, xyz[rows], values, sensor_poses=POSES)) for name in ("ipc", "kedec")
        }
        assert part["codec"] == min(sizes, key=sizes.get) and len(part["blob"]) == min(sizes.values())
    decoded, decoded_features = decode_point_cloud(blob)
    np.testing.assert_array_equal(decoded_features[IDS], features[IDS])
    # One lidar alone gives the plain blob of its smallest codec.
    only_top = {key: value[top] for key, value in features.items()}
    blob = encode_point_cloud_per_lidar(xyz[top], only_top, codecs, "ipc", candidates=("ipc", "kedec"))
    assert detect_point_cloud_codec(blob).name in ("ipc", "kedec")
    with pytest.raises(ValueError, match="candidate"):
        encode_point_cloud_per_lidar(xyz, features, codecs, "ipc")


def test_writer_with_smallest_for_the_raster_lidar(tmp_path: Path):
    """lidar_codec_nonspinning="smallest": the raster lidar takes the smaller of the two codecs, sweep by sweep."""
    metadata = LidarMergedMetadata(
        lidar_metadata_dict={
            LidarID.LIDAR_TOP: metadata_of(LidarID.LIDAR_TOP, SPINNING),
            LidarID.LIDAR_FRONT: metadata_of(LidarID.LIDAR_FRONT, RASTER),
        }
    )
    xyz, features = mixed_sweep()
    merged, _, blob, description = write_and_read(
        tmp_path,
        metadata,
        xyz,
        features,
        lidar_codec="kedec",
        lidar_codec_spinning="ipc_zstd",
        lidar_codec_nonspinning="smallest",
    )
    head = msgpack.unpackb(blob[5:], raw=False)
    assert {part["codec"] for part in head["parts"] if part["ids"] == [FRONT]} <= {"kedec", "ipc_zstd"}
    assert description["lidar_codecs"] == {"LIDAR_TOP": "ipc_zstd", "LIDAR_FRONT": "smallest"}
    assert set(description["codecs"]) == {"kedec", "ipc_zstd"}
    assert len(merged.point_cloud_3d) == len(xyz)


def write_and_read(tmp_path: Path, metadata, lidar_xyz, lidar_features, dataset: str = "test-route", **kwargs):
    """Write one sweep with the lidar writer and read it back, merged and lidar by lidar."""
    from py123d.api.scene.arrow.modalities.arrow_lidar import ArrowLidarReader, ArrowLidarWriter

    writer = ArrowLidarWriter(
        log_dir=tmp_path,
        metadata=metadata,
        log_metadata=LogMetadata(dataset=dataset, split=f"{dataset}_train", log_name="log_001", location=None),
        lidar_store_option="binary",
        **kwargs,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # Spindle says that it fits a configuration on this sweep.
        writer.write_modality(
            Lidar(
                timestamp=Timestamp.from_us(0),
                timestamp_end=Timestamp.from_us(100_000),
                metadata=metadata,
                point_cloud_3d=lidar_xyz,
                point_cloud_features=lidar_features,
            )
        )
    writer.close()
    table = pa.ipc.open_file(str(tmp_path / f"{metadata.modality_key}.arrow")).read_all()
    merged = ArrowLidarReader.read_at_index(0, table, metadata, dataset)
    by_lidar = {
        int(lidar_id): ArrowLidarReader.read_at_index(0, table, metadata, dataset, lidar_id=lidar_id)
        for lidar_id in (metadata if isinstance(metadata, LidarMergedMetadata) else [metadata.lidar_id])
    }
    blob = table[f"{metadata.modality_key}.data"][0].as_py()
    description = None
    if table.schema.metadata and CODEC_METADATA_KEY in table.schema.metadata:
        description = decode_codec_metadata(table.schema.metadata[CODEC_METADATA_KEY])
    return merged, by_lidar, blob, description


def test_writer_routes_by_lidar_model(tmp_path: Path):
    """No package needed: ipc_zstd for the spinning lidar, draco for the rest."""
    metadata = LidarMergedMetadata(
        lidar_metadata_dict={
            LidarID.LIDAR_TOP: metadata_of(LidarID.LIDAR_TOP, SPINNING),
            LidarID.LIDAR_FRONT: metadata_of(LidarID.LIDAR_FRONT, RASTER),
        }
    )
    xyz, features = mixed_sweep()
    merged, by_lidar, blob, description = write_and_read(
        tmp_path, metadata, xyz, features, lidar_codec="draco", lidar_codec_spinning="ipc_zstd"
    )
    assert is_per_lidar_binary(blob)
    np.testing.assert_array_equal(merged.point_cloud_features["row"], features["row"])
    top = features[IDS] == TOP
    np.testing.assert_array_equal(by_lidar[TOP].point_cloud_3d, xyz[top])
    assert len(by_lidar[FRONT].point_cloud_3d) == (~top).sum()
    assert description["codec"] == "per_lidar" and description["version"] == 1
    assert description["lidar_codecs"] == {"LIDAR_TOP": "ipc_zstd", "LIDAR_FRONT": "draco"}
    assert set(description["codecs"]) == {"ipc_zstd", "draco"}


def test_writer_of_one_lidar_uses_its_codec(tmp_path: Path):
    """A lidar file of one lidar (e.g. KITScenes) stores plain blobs of the codec of that lidar."""
    xyz, features = mixed_sweep()
    top = features[IDS] == TOP
    only_top = {key: values[top] for key, values in features.items()}
    metadata = metadata_of(LidarID.LIDAR_TOP, SPINNING)
    merged, _, blob, description = write_and_read(
        tmp_path, metadata, xyz[top], only_top, lidar_codec="kedec", lidar_codec_spinning="ipc_zstd"
    )
    assert blob == encode_point_cloud("ipc_zstd", xyz[top], only_top)
    assert description is None  # As before for IPC.
    np.testing.assert_array_equal(merged.point_cloud_3d, xyz[top])


def test_writer_without_routing_is_unchanged(tmp_path: Path):
    """Logs written with one codec for all lidars: the same blobs and metadata as before, and they read as before."""
    metadata = LidarMergedMetadata(
        lidar_metadata_dict={
            LidarID.LIDAR_TOP: metadata_of(LidarID.LIDAR_TOP, SPINNING),
            LidarID.LIDAR_FRONT: metadata_of(LidarID.LIDAR_FRONT, RASTER),
        }
    )
    xyz, features = mixed_sweep()
    merged, _, blob, description = write_and_read(tmp_path, metadata, xyz, features, lidar_codec="kedec")
    assert blob == encode_point_cloud("kedec", xyz, features, sensor_poses=POSES)
    assert description["codec"] == "kedec" and "lidar_codecs" not in description
    assert len(merged.point_cloud_3d) == len(xyz)


def test_log_writer_config_checks_the_codecs():
    from py123d.api.scene.arrow.utils.log_writer_config import LogWriterConfig

    config = LogWriterConfig(
        lidar_store_option="binary",
        lidar_codec="kedec",
        lidar_codec_spinning="spindle",
        lidar_codecs={"LIDAR_TOP": "laz"},
    )
    assert config.lidar_codecs == {"LIDAR_TOP": "laz"}
    with pytest.raises(AssertionError, match="Invalid Lidar codec"):
        LogWriterConfig(lidar_store_option="binary", lidar_codec="kedec", lidar_codec_spinning="per_lidar")
    with pytest.raises(AssertionError, match="Invalid Lidar codec"):
        LogWriterConfig(lidar_store_option="binary", lidar_codec="kedec", lidar_codecs={"LIDAR_TOP": "unknown"})
    with pytest.raises(AssertionError, match="needs lidar_codec_spinning"):
        LogWriterConfig(lidar_store_option="binary", lidar_codec="kedec", lidar_codec_nonspinning="smallest")


def test_spindle_for_the_spinning_lidar_kedec_for_the_rest(tmp_path: Path):
    """Spindle for the spinning lidar, kedec for the raster lidar (lidar_codec_nonspinning not set)."""
    pytest.importorskip("spindle_lidar")
    from .test_spindle_lidar_io import spinning_sweep

    top_xyz, top_features = spinning_sweep(seed=3)
    xyz, features = mixed_sweep(top_xyz, top_features)
    metadata = LidarMergedMetadata(
        lidar_metadata_dict={
            LidarID.LIDAR_TOP: metadata_of(LidarID.LIDAR_TOP, SPINNING),
            LidarID.LIDAR_FRONT: metadata_of(LidarID.LIDAR_FRONT, RASTER),
        }
    )
    merged, by_lidar, blob, description = write_and_read(
        tmp_path,
        metadata,
        xyz,
        features,
        dataset="test-route-spindle",
        lidar_codec="kedec",
        lidar_codec_spinning="spindle",
    )
    assert is_per_lidar_binary(blob)
    assert description["lidar_codecs"] == {"LIDAR_TOP": "spindle", "LIDAR_FRONT": "kedec"}
    assert description["codecs"]["spindle"]["options"]["spindle_dataset"] == "test-route-spindle"
    top = features[IDS] == TOP
    # Spindle keeps the order: the rows of the top lidar are at their places, within 2 cm.
    np.testing.assert_array_equal(merged.point_cloud_features["row"][top], features["row"][top])
    error = np.linalg.norm(merged.point_cloud_3d[top].astype(np.float64) - xyz[top], axis=1)
    assert error.max() <= 0.02
    for key in (CHANNEL, TIMESTAMPS, IDS):
        np.testing.assert_array_equal(merged.point_cloud_features[key][top], features[key][top])
    rows = merged.point_cloud_features["row"][~top].astype(np.int64)
    assert np.linalg.norm(merged.point_cloud_3d[~top].astype(np.float64) - xyz[rows], axis=1).max() <= 0.02 + 1e-6
    assert len(by_lidar[TOP].point_cloud_3d) == top.sum() and len(by_lidar[FRONT].point_cloud_3d) == (~top).sum()
