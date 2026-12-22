"""Roundtrip tests for the BoxDetectionsEvidence writer and reader, alone and through the log writer and scene API."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa

from py123d.api.scene.arrow.arrow_log_writer import ArrowLogWriter
from py123d.api.scene.arrow.arrow_scene_api import MODALITY_READERS, ArrowSceneAPI
from py123d.api.scene.arrow.modalities.arrow_box_detections_evidence import (
    ArrowBoxDetectionsEvidenceReader,
    ArrowBoxDetectionsEvidenceWriter,
)
from py123d.api.scene.arrow.utils.log_writer_config import LogWriterConfig
from py123d.datatypes import (
    BoxDetectionAttributes,
    BoxDetectionEvidence,
    BoxDetectionSE3,
    BoxDetectionsEvidence,
    BoxDetectionsEvidenceMetadata,
    BoxDetectionsSE3,
    CameraID,
    ModalityType,
    Timestamp,
)
from py123d.datatypes.detections.box_detection_label import DefaultBoxDetectionLabel
from py123d.geometry.bounding_box import BoundingBoxSE3
from py123d.geometry.pose import PoseSE3
from py123d.parser.base_dataset_parser import ModalitiesSync

from ..conftest import make_box_detections_metadata, make_log_metadata
from .test_arrow_log_writer import _make_ego

NAN = float("nan")


def _metadata() -> BoxDetectionsEvidenceMetadata:
    return BoxDetectionsEvidenceMetadata(camera_ids=["ftcam_f0", "ftcam_b0"], min_lidar_points=5)


def _evidence(ts_us: int, tokens=("a", "b")) -> BoxDetectionsEvidence:
    rows = {
        "a": BoxDetectionEvidence("a", 1 | 4, 25, [True, False], [0.75, NAN]),
        "b": BoxDetectionEvidence("b", 0, None, [False, False], [0.0, NAN]),
    }
    return BoxDetectionsEvidence([rows[t] for t in tokens], Timestamp.from_us(ts_us), _metadata())


def _assert_same(result: BoxDetectionsEvidence, expected: BoxDetectionsEvidence) -> None:
    assert result.timestamp.time_us == expected.timestamp.time_us
    assert len(result) == len(expected)
    for r, e in zip(result, expected):
        assert r.track_token == e.track_token
        assert r.flags == e.flags
        assert r.num_lidar_points == e.num_lidar_points
        np.testing.assert_array_equal(r.camera_visible, e.camera_visible)
        np.testing.assert_array_equal(r.camera_visible_fraction, e.camera_visible_fraction)  # NaN equals NaN here


class TestBoxDetectionsEvidenceRoundtrip:
    def _write_and_read(self, log_dir: Path, frames) -> pa.Table:
        writer = ArrowBoxDetectionsEvidenceWriter(log_dir=log_dir, metadata=_metadata(), ipc_compression="zstd")
        for frame in frames:
            writer.write_modality(frame)
        writer.close()
        return pa.ipc.open_file(str(log_dir / "box_detections_evidence.arrow")).read_all()

    def test_frames(self, tmp_path: Path):
        frames = [_evidence(1000), _evidence(2000, tokens=("b",))]
        table = self._write_and_read(tmp_path, frames)
        assert table.num_rows == 2
        for i, frame in enumerate(frames):
            _assert_same(ArrowBoxDetectionsEvidenceReader.read_at_index(i, table, _metadata(), "test"), frame)

    def test_empty_frame(self, tmp_path: Path):
        table = self._write_and_read(tmp_path, [_evidence(1000, tokens=())])
        result = ArrowBoxDetectionsEvidenceReader.read_at_index(0, table, _metadata(), "test")
        assert result is not None and len(result) == 0

    def test_schema(self, tmp_path: Path):
        table = self._write_and_read(tmp_path, [_evidence(1000)])
        types = {name: str(table.schema.field(name).type) for name in table.column_names}
        assert types == {
            "box_detections_evidence.timestamp_us": "int64",
            "box_detections_evidence.track_token": "list<item: string>",
            "box_detections_evidence.flags": "list<item: uint32>",
            "box_detections_evidence.num_lidar_points": "list<item: int32>",
            "box_detections_evidence.camera_visible": "list<item: list<item: bool>>",
            "box_detections_evidence.camera_visible_fraction": "list<item: list<item: float>>",
        }
        assert table["box_detections_evidence.num_lidar_points"][0].as_py() == [25, None]

    def test_read_column(self, tmp_path: Path):
        table = self._write_and_read(tmp_path, [_evidence(1000)])
        flags = ArrowBoxDetectionsEvidenceReader.read_column_at_index(0, table, _metadata(), "flags", "test")
        assert flags == [5, 0]
        ts = ArrowBoxDetectionsEvidenceReader.read_column_at_index(
            0, table, _metadata(), "timestamp_us", "test", deserialize=True
        )
        assert ts == Timestamp.from_us(1000)

    def test_registered_reader(self):
        assert MODALITY_READERS[ModalityType.BOX_DETECTIONS_EVIDENCE] is ArrowBoxDetectionsEvidenceReader


def _boxes(ts_us: int, tokens=("a", "b")) -> BoxDetectionsSE3:
    boxes = [
        BoxDetectionSE3(
            BoxDetectionAttributes(DefaultBoxDetectionLabel.VEHICLE, t),
            BoundingBoxSE3(PoseSE3(float(i), 0.0, 0.0, 1.0, 0.0, 0.0, 0.0), 4.0, 2.0, 1.5),
        )
        for i, t in enumerate(tokens)
    ]
    return BoxDetectionsSE3(boxes, Timestamp.from_us(ts_us), make_box_detections_metadata())


class TestBoxDetectionsEvidenceInLog:
    """Written next to the boxes by the log writer, read back by frame time through the scene API."""

    def test_log_roundtrip(self, tmp_path: Path):
        writer = ArrowLogWriter(LogWriterConfig(), logs_root=tmp_path, sensors_root=tmp_path)
        log_metadata = make_log_metadata()
        writer.reset(log_metadata)
        frames = {0: ("a", "b"), 100_000: ("b",), 200_000: ()}
        for ts, tokens in frames.items():
            modalities = [_make_ego(ts), _boxes(ts, tokens), _evidence(ts, tokens)]
            writer.write_sync(ModalitiesSync(timestamp=Timestamp.from_us(ts), modalities=modalities))
        writer.close()

        scene = ArrowSceneAPI(tmp_path / log_metadata.split / log_metadata.log_name)
        metadata = scene.get_box_detections_evidence_metadata()
        assert metadata.camera_ids == [CameraID.FTCAM_F0, CameraID.FTCAM_B0]
        assert metadata.flag_names == ["lidar_detection", "camera_detection", "lidar_points"]
        assert metadata.min_lidar_points == 5
        assert [t.time_us for t in scene.get_all_box_detections_evidence_timestamps()] == list(frames)

        for i, (ts, tokens) in enumerate(frames.items()):
            evidence = scene.get_box_detections_evidence_at_iteration(i)
            _assert_same(evidence, _evidence(ts, tokens))
            boxes = scene.get_box_detections_se3_at_timestamp(ts)
            assert [e.track_token for e in evidence] == [b.attributes.track_token for b in boxes]

        evidence = scene.get_box_detections_evidence_at_timestamp(0)
        assert evidence.flag("lidar_points").tolist() == [True, False]
        assert evidence.camera_visible("ftcam_f0").tolist() == [True, False]
        assert scene.get_box_detections_evidence_at_timestamp(50_000) is None
