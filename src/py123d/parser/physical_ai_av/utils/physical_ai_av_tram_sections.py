"""PAI-AV boxes a tram by section, the first as ``train_or_tram_car`` and the next often as ``trailer`` (log 56bc51b9:
train, trailer, train; in 500 logs of its train split 574 train boxes and 324 such trailers). Read back, a trailer box
end to end with a train box, along the chain, is a train section, so that a tram is one class (KE:SAI, 13 Dec 2026).

The link, as measured on the labels: the two boxes' axes within ``MAX_ANGLE_DEG``, the one's centre within
``MAX_OFFSET_M`` of the other's axis, their facing ends less than ``MAX_GAP_M`` apart."""

from __future__ import annotations

import math
from typing import List

from py123d.datatypes.detections.box_detections import BoxDetectionAttributes, BoxDetectionSE3
from py123d.parser.registry import PhysicalAIAVBoxDetectionLabel

MAX_ANGLE_DEG = 10.0
MAX_OFFSET_M = 1.5
MAX_GAP_M = 4.0
_SECTIONS = (PhysicalAIAVBoxDetectionLabel.TRAIN_OR_TRAM_CAR, PhysicalAIAVBoxDetectionLabel.TRAILER)


def _yaw(box: BoxDetectionSE3) -> float:
    return box.bounding_box_se3.center_se2.yaw


def _end_to_end(a: BoxDetectionSE3, b: BoxDetectionSE3) -> bool:
    """Whether ``b`` lies on ``a``'s axis with their facing ends less than ``MAX_GAP_M`` apart."""
    ca, cb = a.bounding_box_se3.center_se2, b.bounding_box_se3.center_se2
    dx, dy = cb.x - ca.x, cb.y - ca.y
    along = dx * math.cos(ca.yaw) + dy * math.sin(ca.yaw)
    across = abs(-dx * math.sin(ca.yaw) + dy * math.cos(ca.yaw))
    angle = abs((cb.yaw - ca.yaw + math.pi / 2) % math.pi - math.pi / 2)
    gap = abs(along) - (a.bounding_box_se3.length + b.bounding_box_se3.length) / 2
    return math.degrees(angle) <= MAX_ANGLE_DEG and across <= MAX_OFFSET_M and gap <= MAX_GAP_M


def tram_trailers_as_train(boxes: List[BoxDetectionSE3]) -> List[BoxDetectionSE3]:
    """``boxes`` (one frame's) with every trailer linked to a train box, directly or through other sections, labelled
    ``TRAIN_OR_TRAM_CAR``; every other box as it was."""
    sections = [i for i, b in enumerate(boxes) if b.attributes.label in _SECTIONS]
    in_tram = {i for i in sections if boxes[i].attributes.label == PhysicalAIAVBoxDetectionLabel.TRAIN_OR_TRAM_CAR}
    todo = list(in_tram)
    while todo:
        k = todo.pop()
        for j in sections:
            if j not in in_tram and _end_to_end(boxes[k], boxes[j]):
                in_tram.add(j)
                todo.append(j)
    out = list(boxes)
    for i in in_tram:
        box = boxes[i]
        if box.attributes.label == PhysicalAIAVBoxDetectionLabel.TRAILER:
            attributes = BoxDetectionAttributes(
                label=PhysicalAIAVBoxDetectionLabel.TRAIN_OR_TRAM_CAR,
                track_token=box.attributes.track_token,
                num_lidar_points=box.attributes.num_lidar_points,
            )
            out[i] = BoxDetectionSE3(
                attributes=attributes, bounding_box_se3=box.bounding_box_se3, velocity_3d=box.velocity_3d
            )
    return out
