"""PAI-AV boxes a tram by section, the first as train_or_tram_car and the next often as trailer; read back, a trailer
end to end with a train box, along the chain, is a train section (KE:SAI, 13 Dec 2026)."""

from __future__ import annotations

import math
from pathlib import Path

import pyarrow as pa

from py123d.api.scene.arrow.modalities.arrow_box_detections_se3 import (
    ArrowBoxDetectionsSE3Reader,
    ArrowBoxDetectionsSE3Writer,
)
from py123d.datatypes import Timestamp
from py123d.datatypes.detections.box_detections import BoxDetectionAttributes, BoxDetectionSE3, BoxDetectionsSE3
from py123d.datatypes.detections.box_detections_metadata import BoxDetectionsSE3Metadata
from py123d.geometry.bounding_box import BoundingBoxSE3
from py123d.geometry.pose import PoseSE3
from py123d.parser.registry import PhysicalAIAVBoxDetectionLabel as L

METADATA = BoxDetectionsSE3Metadata(L)


def _box(
    token: str, label: L, along_m: float, length_m: float, heading_rad: float, across_m: float = 0.0, yaw_rad=None
) -> BoxDetectionSE3:
    """A box ``along_m`` along a line at ``heading_rad`` through (100, 50) and ``across_m`` to its left, heading that
    way (or ``yaw_rad``)."""
    yaw = heading_rad if yaw_rad is None else yaw_rad
    half = yaw / 2
    return BoxDetectionSE3(
        attributes=BoxDetectionAttributes(label=label, track_token=token, num_lidar_points=50),
        bounding_box_se3=BoundingBoxSE3(
            center_se3=PoseSE3(
                x=100.0 + along_m * math.cos(heading_rad) - across_m * math.sin(heading_rad),
                y=50.0 + along_m * math.sin(heading_rad) + across_m * math.cos(heading_rad),
                z=1.8,
                qw=math.cos(half),
                qx=0.0,
                qy=0.0,
                qz=math.sin(half),
            ),
            length=length_m,
            width=2.6,
            height=3.6,
        ),
        velocity_3d=None,
    )


def _read_back(log_dir: Path, boxes: list[BoxDetectionSE3]) -> dict[str, L]:
    writer = ArrowBoxDetectionsSE3Writer(log_dir=log_dir, metadata=METADATA)
    writer.write_modality(BoxDetectionsSE3(box_detections=boxes, timestamp=Timestamp.from_us(1000), metadata=METADATA))
    writer.close()
    table = pa.ipc.open_file(str(log_dir / f"{METADATA.modality_key}.arrow")).read_all()
    read = ArrowBoxDetectionsSE3Reader.read_at_index(0, table, METADATA, "physical-ai-av")
    return {b.attributes.track_token: b.attributes.label for b in read.box_detections}


def test_a_tram_s_trailer_sections_read_as_train_and_other_boxes_keep_their_label(tmp_path: Path):
    heading = math.radians(30.0)  # a turned tram: the link goes along the boxes' axis, not along x
    boxes = [
        _box("tram1", L.TRAIN_OR_TRAM_CAR, 0.0, 10.8, heading),
        _box("tram2", L.TRAILER, 11.8, 10.8, heading),  # 1 m behind the train
        _box("tram3", L.TRAILER, 23.6, 10.8, heading),  # 1 m behind the first trailer: in the chain
        _box("lorry_trailer", L.TRAILER, 80.0, 12.0, heading),  # far from any train
        _box("car", L.AUTOMOBILE, -8.65, 4.5, heading),  # 1 m in front of the tram, no section
    ]
    assert _read_back(tmp_path, boxes) == {
        "tram1": L.TRAIN_OR_TRAM_CAR,
        "tram2": L.TRAIN_OR_TRAM_CAR,
        "tram3": L.TRAIN_OR_TRAM_CAR,
        "lorry_trailer": L.TRAILER,
        "car": L.AUTOMOBILE,
    }


def test_a_trailer_beside_a_train_or_turned_against_it_keeps_its_label(tmp_path: Path):
    heading = 0.0
    beside = _box("beside", L.TRAILER, 11.8, 10.8, heading, across_m=3.0)  # a track over: 3 m off the train's axis
    turned = _box("turned", L.TRAILER, -11.8, 10.8, heading, yaw_rad=math.radians(25.0))  # end to end, 25 deg off
    labels = _read_back(tmp_path, [_box("tram1", L.TRAIN_OR_TRAM_CAR, 0.0, 10.8, heading), beside, turned])
    assert labels["beside"] == L.TRAILER and labels["turned"] == L.TRAILER
