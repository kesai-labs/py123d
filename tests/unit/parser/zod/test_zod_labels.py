import numpy as np

from py123d.parser.registry import ZodBoxDetectionLabel
from py123d.parser.zod.utils.zod_utils import zod_objects_to_boxes

from .zod_fixtures import LIDAR_TO_EGO, zod_object


def test_an_unknown_class_or_type_is_inconclusive():
    objects = [zod_object("a", "Vehicle", "Hovercraft", location=[0.0, 10.0, 0.0])]
    _, labels, _ = zod_objects_to_boxes(objects, LIDAR_TO_EGO, np.eye(4))
    assert labels == [ZodBoxDetectionLabel.INCONCLUSIVE]
