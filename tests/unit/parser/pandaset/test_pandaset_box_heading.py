"""A PandaSet cuboid's front is along its own y-axis: the converted box's x-axis must point there."""

import gzip
import pickle

import numpy as np
import pandas as pd

from py123d.datatypes import Timestamp
from py123d.parser.pandaset.pandaset_parser import _extract_pandaset_box_detections
from py123d.parser.pandaset.utils.pandaset_constants import PANDASET_BOX_DETECTIONS_SE3_METADATA


def test_a_converted_box_faces_the_way_pandaset_s_cuboid_faces(tmp_path):
    # PandaSet's own cuboid: x to its right, y to its front, dimensions.y its length; a car at raw yaw 0.3 drives
    # towards 0.3 + 90 degrees (how PandaSet's moving cuboids move, frame to frame).
    raw_yaw = 0.3
    cuboids = pd.DataFrame(
        {
            "uuid": ["car"],
            "label": ["Car"],
            "yaw": [raw_yaw],
            "position.x": [10.0],
            "position.y": [5.0],
            "position.z": [1.0],
            "dimensions.x": [1.9],
            "dimensions.y": [4.6],
            "dimensions.z": [1.5],
            "cuboids.sensor_id": [-1],
            "cuboids.sibling_id": ["-"],
        }
    )
    (tmp_path / "annotations" / "cuboids").mkdir(parents=True)
    with gzip.open(tmp_path / "annotations" / "cuboids" / "00.pkl.gz", "wb") as f:
        pickle.dump(cuboids, f)

    (box,) = _extract_pandaset_box_detections(
        tmp_path, 0, Timestamp.from_us(0), PANDASET_BOX_DETECTIONS_SE3_METADATA
    ).box_detections

    heading = box.bounding_box_se3.center_se3.yaw
    assert abs((heading - (raw_yaw + np.pi / 2) + np.pi) % (2 * np.pi) - np.pi) < 1e-6
    assert (box.bounding_box_se3.length, box.bounding_box_se3.width) == (4.6, 1.9)
