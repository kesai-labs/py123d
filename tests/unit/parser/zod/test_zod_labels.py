import numpy as np

from py123d.parser.registry import BOX_DETECTION_LABEL_REGISTRY, DefaultBoxDetectionLabel, ZodBoxDetectionLabel
from py123d.parser.zod.utils.zod_constants import ZOD_BOX_DETECTION_LABELS
from py123d.parser.zod.utils.zod_utils import zod_objects_to_boxes

from .zod_fixtures import LIDAR_TO_EGO, zod_object

# Every (class, type) of a 3D box in the object_detection.json of the 100k ZOD frames.
ZOD_3D_CLASS_TYPES = {
    ("Animal", "Animal"),
    ("DynamicBarrier", None),
    ("Inconclusive", None),
    ("Pedestrian", "Pedestrian"),
    *(
        ("PoleObject", t)
        for t in ("Inconclusive", "LampPole", "LandmarkPole", "LargeLandmarkPole", "Other", "Pillar", None)
    ),
    ("TrafficBeacon", None),
    *(("TrafficGuide", t) for t in ("Attention", "Bollard", "Inconclusive", "Other", "Reflector", "SnowMarker", None)),
    ("TrafficSign", None),
    ("TrafficSignal", None),
    *(
        ("Vehicle", t)
        for t in ("Bus", "Car", "HeavyEquip", "Inconclusive", "Other", "Trailer", "TramTrain", "Truck", "Van", None)
    ),
    *(
        ("VulnerableVehicle", t)
        for t in (
            "Bicycle",
            "Inconclusive",
            "Motorcycle",
            "Other",
            "PersonalTransporter",
            "Stroller",
            "Wheelchair",
            None,
        )
    ),
}


def test_every_class_and_type_of_the_zod_boxes_has_a_label():
    assert BOX_DETECTION_LABEL_REGISTRY["ZodBoxDetectionLabel"] is ZodBoxDetectionLabel
    assert set(ZOD_BOX_DETECTION_LABELS) == ZOD_3D_CLASS_TYPES


def test_the_default_labels_of_the_suggested_mapping():
    expected = {
        ("Vehicle", "Van"): DefaultBoxDetectionLabel.VEHICLE,
        ("Vehicle", "TramTrain"): DefaultBoxDetectionLabel.TRAIN,
        ("VulnerableVehicle", "Bicycle"): DefaultBoxDetectionLabel.TWO_WHEELER,
        ("VulnerableVehicle", "Wheelchair"): DefaultBoxDetectionLabel.OTHER,
        ("Pedestrian", "Pedestrian"): DefaultBoxDetectionLabel.PERSON,
        ("TrafficSignal", None): DefaultBoxDetectionLabel.TRAFFIC_LIGHT,
        ("TrafficGuide", "Bollard"): DefaultBoxDetectionLabel.BARRIER,
        ("PoleObject", "LampPole"): DefaultBoxDetectionLabel.GENERIC_OBJECT,
        ("Inconclusive", None): DefaultBoxDetectionLabel.OTHER,
    }
    for class_type, default_label in expected.items():
        assert ZOD_BOX_DETECTION_LABELS[class_type].to_default() == default_label, class_type


def test_an_unknown_class_or_type_is_inconclusive():
    objects = [zod_object("a", "Vehicle", "Hovercraft", location=[0.0, 10.0, 0.0])]
    _, labels, _ = zod_objects_to_boxes(objects, LIDAR_TO_EGO, np.eye(4))
    assert labels == [ZodBoxDetectionLabel.INCONCLUSIVE]
