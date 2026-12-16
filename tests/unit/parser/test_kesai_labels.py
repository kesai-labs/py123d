"""The KE:SAI box labels must be the autolabeler's own enum (kesai-labs/autolabeler, autolabeler.core.taxonomy): a
label log stores the label by its value, so a reader with another list would read another class."""

from py123d.datatypes.detections.box_detection_label import DefaultBoxDetectionLabel
from py123d.parser.registry import KesaiBoxDetectionLabel

AUTOLABELER_CLASSES = {
    "CAR": (0, "VEHICLE"),
    "VAN": (1, "VEHICLE"),
    "TRUCK": (2, "VEHICLE"),
    "BUS": (3, "VEHICLE"),
    "TRAILER": (4, "VEHICLE"),
    "CONSTRUCTION_VEHICLE": (5, "VEHICLE"),
    "EMERGENCY_VEHICLE": (6, "VEHICLE"),
    "PEDESTRIAN": (7, "PERSON"),
    "TRAFFIC_OFFICER": (8, "PERSON"),
    "BICYCLE": (9, "TWO_WHEELER"),
    "MOTORCYCLE": (10, "TWO_WHEELER"),
    "SCOOTER": (11, "TWO_WHEELER"),
    "TRAFFIC_SIGN": (12, "TRAFFIC_SIGN"),
    "BARRIER": (13, "BARRIER"),
    "TRAFFIC_CONE": (14, "TRAFFIC_CONE"),
    "GENERIC_OBJECT": (15, "GENERIC_OBJECT"),
    "TRAFFIC_LIGHT": (16, "TRAFFIC_LIGHT"),
    "TRAIN": (17, "TRAIN"),
    "ANIMAL": (18, "ANIMAL"),
    "OTHER": (19, "OTHER"),
    "POLE": (20, "GENERIC_OBJECT"),
    "BIN": (21, "GENERIC_OBJECT"),
    "BOLLARD": (22, "BARRIER"),
    "PARKED_TWO_WHEELER": (23, "TWO_WHEELER"),
}


def test_kesai_labels_match_the_autolabeler():
    assert {label.name: label.value for label in KesaiBoxDetectionLabel} == {
        name: value for name, (value, _) in AUTOLABELER_CLASSES.items()
    }
    for name, (_, default) in AUTOLABELER_CLASSES.items():
        assert KesaiBoxDetectionLabel[name].to_default() == DefaultBoxDetectionLabel[default], name
