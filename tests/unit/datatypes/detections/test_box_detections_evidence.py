"""Tests for the box detections evidence datatypes."""

from __future__ import annotations

import numpy as np
import pytest

from py123d.datatypes import (
    BoxDetectionEvidence,
    BoxDetectionsEvidence,
    BoxDetectionsEvidenceMetadata,
    CameraID,
    ModalityType,
    Timestamp,
)
from py123d.datatypes.detections.box_detections_evidence import DEFAULT_BOX_EVIDENCE_FLAGS


def _metadata() -> BoxDetectionsEvidenceMetadata:
    return BoxDetectionsEvidenceMetadata(camera_ids=[CameraID.PCAM_F0, "pcam_b0"], min_lidar_points=5)


class TestBoxDetectionsEvidenceMetadata:
    def test_defaults(self):
        metadata = BoxDetectionsEvidenceMetadata()
        assert metadata.flag_names == list(DEFAULT_BOX_EVIDENCE_FLAGS)
        assert metadata.flag_names == ["lidar_detection", "camera_detection", "lidar_points"]
        assert metadata.camera_ids == []
        assert metadata.min_lidar_points is None
        assert metadata.modality_type == ModalityType.BOX_DETECTIONS_EVIDENCE
        assert metadata.modality_key == "box_detections_evidence"

    def test_camera_ids_are_camera_id_enums(self):
        assert _metadata().camera_ids == [CameraID.PCAM_F0, CameraID.PCAM_B0]
        assert _metadata().camera_index("pcam_b0") == 1

    def test_flag_bits_follow_the_order_of_the_names(self):
        metadata = BoxDetectionsEvidenceMetadata(flag_names=["lidar_detection", "lidar_points", "track_short"])
        assert metadata.flag_bit("lidar_detection") == 1
        assert metadata.flag_bit("lidar_points") == 2
        assert metadata.flag_bit("track_short") == 4
        with pytest.raises(ValueError):
            metadata.flag_bit("camera_detection")

    def test_at_most_32_flags(self):
        with pytest.raises(AssertionError):
            BoxDetectionsEvidenceMetadata(flag_names=[f"flag_{i}" for i in range(33)])

    def test_dict_roundtrip(self):
        metadata = BoxDetectionsEvidenceMetadata(
            flag_names=["lidar_detection", "track_weak"], camera_ids=["ftcam_f0"], min_lidar_points=3
        )
        restored = BoxDetectionsEvidenceMetadata.from_dict(metadata.to_dict())
        assert restored.flag_names == ["lidar_detection", "track_weak"]
        assert restored.camera_ids == [CameraID.FTCAM_F0]
        assert restored.min_lidar_points == 3
        assert metadata.to_dict()["camera_ids"] == ["ftcam_f0"]


class TestBoxDetectionEvidence:
    def test_fraction_defaults_to_unknown(self):
        evidence = BoxDetectionEvidence("a", flags=5, num_lidar_points=12, camera_visible=[True, False])
        assert evidence.camera_visible.dtype == np.bool_
        assert evidence.camera_visible.tolist() == [True, False]
        assert evidence.camera_visible_fraction.dtype == np.float32
        assert np.isnan(evidence.camera_visible_fraction).all()
        assert evidence.camera_visible_fraction.shape == (2,)

    def test_no_cameras(self):
        evidence = BoxDetectionEvidence("a", flags=0)
        assert evidence.num_lidar_points is None
        assert evidence.camera_visible.shape == (0,) and evidence.camera_visible_fraction.shape == (0,)

    def test_fraction_must_match_the_cameras(self):
        with pytest.raises(AssertionError):
            BoxDetectionEvidence("a", flags=0, camera_visible=[True], camera_visible_fraction=[0.5, 0.5])


class TestBoxDetectionsEvidence:
    def _frame(self) -> BoxDetectionsEvidence:
        metadata = _metadata()
        boxes = [
            BoxDetectionEvidence("a", flags=1 | 4, num_lidar_points=20, camera_visible=[True, False]),
            BoxDetectionEvidence("b", flags=0, num_lidar_points=0, camera_visible=[False, False]),
            BoxDetectionEvidence("c", flags=2, num_lidar_points=3, camera_visible=[False, True]),
        ]
        return BoxDetectionsEvidence(boxes, Timestamp.from_us(1000), metadata)

    def test_container(self):
        frame = self._frame()
        assert len(frame) == 3
        assert [e.track_token for e in frame] == ["a", "b", "c"]
        assert frame[1].track_token == "b"
        assert frame.get_by_track_token("c").num_lidar_points == 3
        assert frame.get_by_track_token("z") is None
        assert frame.timestamp.time_us == 1000
        assert frame.modality_type == ModalityType.BOX_DETECTIONS_EVIDENCE

    def test_flag_per_box(self):
        frame = self._frame()
        assert frame.flag("lidar_detection").tolist() == [True, False, False]
        assert frame.flag("camera_detection").tolist() == [False, False, True]
        assert frame.flag("lidar_points").tolist() == [True, False, False]

    def test_camera_visible_per_box(self):
        frame = self._frame()
        assert frame.camera_visible("pcam_f0").tolist() == [True, False, False]
        assert frame.camera_visible(CameraID.PCAM_B0).tolist() == [False, False, True]
