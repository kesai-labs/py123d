import pytest

from py123d.parser.registry import BOX_DETECTION_LABEL_REGISTRY, DefaultBoxDetectionLabel, ZodBoxDetectionLabel
from py123d.parser.zod.utils.zod_constants import ZOD_BOX_DETECTION_LABELS
from py123d.parser.zod.utils.zod_utils import zod_box_label

# Every (class, type) of a 3D box in the object_detection.json of the 100k ZOD frames, with the default label.
# A type of None is an object of a typed class marked unclear (these carry no type).
ZOD_3D_CLASS_TYPES = {
    ("Animal", "Animal"): DefaultBoxDetectionLabel.ANIMAL,
    ("DynamicBarrier", None): DefaultBoxDetectionLabel.BARRIER,
    ("Inconclusive", None): DefaultBoxDetectionLabel.OTHER,
    ("Pedestrian", "Pedestrian"): DefaultBoxDetectionLabel.PERSON,
    ("PoleObject", "Inconclusive"): DefaultBoxDetectionLabel.GENERIC_OBJECT,
    ("PoleObject", "LampPole"): DefaultBoxDetectionLabel.GENERIC_OBJECT,
    ("PoleObject", "LandmarkPole"): DefaultBoxDetectionLabel.GENERIC_OBJECT,
    ("PoleObject", "LargeLandmarkPole"): DefaultBoxDetectionLabel.GENERIC_OBJECT,
    ("PoleObject", "Other"): DefaultBoxDetectionLabel.GENERIC_OBJECT,
    ("PoleObject", "Pillar"): DefaultBoxDetectionLabel.GENERIC_OBJECT,
    ("PoleObject", None): DefaultBoxDetectionLabel.GENERIC_OBJECT,
    ("TrafficBeacon", None): DefaultBoxDetectionLabel.GENERIC_OBJECT,
    ("TrafficGuide", "Attention"): DefaultBoxDetectionLabel.BARRIER,
    ("TrafficGuide", "Bollard"): DefaultBoxDetectionLabel.BARRIER,
    ("TrafficGuide", "Inconclusive"): DefaultBoxDetectionLabel.BARRIER,
    ("TrafficGuide", "Other"): DefaultBoxDetectionLabel.BARRIER,
    ("TrafficGuide", "Reflector"): DefaultBoxDetectionLabel.BARRIER,
    ("TrafficGuide", "SnowMarker"): DefaultBoxDetectionLabel.BARRIER,
    ("TrafficGuide", None): DefaultBoxDetectionLabel.BARRIER,
    ("TrafficSign", None): DefaultBoxDetectionLabel.TRAFFIC_SIGN,
    ("TrafficSignal", None): DefaultBoxDetectionLabel.TRAFFIC_LIGHT,
    ("Vehicle", "Bus"): DefaultBoxDetectionLabel.VEHICLE,
    ("Vehicle", "Car"): DefaultBoxDetectionLabel.VEHICLE,
    ("Vehicle", "HeavyEquip"): DefaultBoxDetectionLabel.VEHICLE,
    ("Vehicle", "Inconclusive"): DefaultBoxDetectionLabel.VEHICLE,
    ("Vehicle", "Other"): DefaultBoxDetectionLabel.VEHICLE,
    ("Vehicle", "Trailer"): DefaultBoxDetectionLabel.VEHICLE,
    ("Vehicle", "TramTrain"): DefaultBoxDetectionLabel.TRAIN,
    ("Vehicle", "Truck"): DefaultBoxDetectionLabel.VEHICLE,
    ("Vehicle", "Van"): DefaultBoxDetectionLabel.VEHICLE,
    ("Vehicle", None): DefaultBoxDetectionLabel.VEHICLE,
    ("VulnerableVehicle", "Bicycle"): DefaultBoxDetectionLabel.TWO_WHEELER,
    ("VulnerableVehicle", "Inconclusive"): DefaultBoxDetectionLabel.OTHER,
    ("VulnerableVehicle", "Motorcycle"): DefaultBoxDetectionLabel.TWO_WHEELER,
    ("VulnerableVehicle", "Other"): DefaultBoxDetectionLabel.OTHER,
    ("VulnerableVehicle", "PersonalTransporter"): DefaultBoxDetectionLabel.OTHER,
    ("VulnerableVehicle", "Stroller"): DefaultBoxDetectionLabel.OTHER,
    ("VulnerableVehicle", "Wheelchair"): DefaultBoxDetectionLabel.OTHER,
    ("VulnerableVehicle", None): DefaultBoxDetectionLabel.OTHER,
}


def test_the_zod_label_is_registered():
    assert BOX_DETECTION_LABEL_REGISTRY["ZodBoxDetectionLabel"] is ZodBoxDetectionLabel


@pytest.mark.parametrize("class_type, default_label", sorted(ZOD_3D_CLASS_TYPES.items(), key=str))
def test_every_class_and_type_of_the_zod_boxes_maps_to_the_expected_default_label(class_type, default_label):
    assert class_type in ZOD_BOX_DETECTION_LABELS, f"{class_type} has no ZOD label"
    assert zod_box_label(*class_type).to_default() == default_label


def test_every_zod_label_is_used_and_maps_to_a_default_label():
    used = set(ZOD_BOX_DETECTION_LABELS.values())
    for label in ZodBoxDetectionLabel:
        assert label in used, f"{label} is not produced by any (class, type)"
        assert isinstance(label.to_default(), DefaultBoxDetectionLabel)


def test_an_unknown_type_falls_back_to_its_class_and_an_unknown_class_to_inconclusive():
    assert zod_box_label("Vehicle", "Hovercraft") == ZodBoxDetectionLabel.VEHICLE_OTHER
    assert zod_box_label("TrafficGuide", "Cone") == ZodBoxDetectionLabel.TRAFFIC_GUIDE_OTHER
    assert zod_box_label("Spaceship", None) == ZodBoxDetectionLabel.INCONCLUSIVE
