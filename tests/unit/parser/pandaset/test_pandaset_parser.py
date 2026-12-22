import gzip
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from py123d.datatypes.time.timestamp import Timestamp
from py123d.parser.pandaset.pandaset_parser import _extract_pandaset_box_detections
from py123d.parser.pandaset.utils.pandaset_constants import PANDASET_BOX_DETECTIONS_SE3_METADATA


def _write_cuboids(log_path: Path, yaw: float) -> None:
    """One car of 5 m by 2 m, as PandaSet stores it: ``dimensions.y`` is its length."""
    cuboids = pd.DataFrame(
        {
            "uuid": ["car"],
            "label": ["Car"],
            "yaw": [yaw],
            "position.x": [10.0],
            "position.y": [20.0],
            "position.z": [1.0],
            "dimensions.x": [2.0],
            "dimensions.y": [5.0],
            "dimensions.z": [1.5],
            "cuboids.sensor_id": [-1],
            "cuboids.sibling_id": ["-"],
        }
    )
    folder = log_path / "annotations" / "cuboids"
    folder.mkdir(parents=True)
    with gzip.open(folder / "00.pkl.gz", "wb") as f:
        pickle.dump(cuboids, f)


class TestExtractPandasetBoxDetections:
    """The boxes of a PandaSet log, from its cuboid annotations."""

    @pytest.mark.parametrize("yaw", [0.0, 0.3, -2.0])
    def test_a_box_faces_the_way_its_cuboid_does(self, tmp_path: Path, yaw: float) -> None:
        """A PandaSet cuboid's front is along its own y-axis: at yaw 0 it faces the world's +y, and the yaw turns it
        counter-clockwise from there. A 123D box's front is along its x-axis."""
        _write_cuboids(tmp_path, yaw)

        detections = _extract_pandaset_box_detections(
            tmp_path, 0, Timestamp.from_us(0), PANDASET_BOX_DETECTIONS_SE3_METADATA
        )

        box = detections.box_detections[0].bounding_box_se3
        front, left = box.center_se3.rotation_matrix[:, 0], box.center_se3.rotation_matrix[:, 1]
        assert front == pytest.approx([-np.sin(yaw), np.cos(yaw), 0.0], abs=1e-9)
        assert left == pytest.approx([-np.cos(yaw), -np.sin(yaw), 0.0], abs=1e-9)
        assert (box.length, box.width, box.height) == (5.0, 2.0, 1.5)
        assert (box.center_se3.x, box.center_se3.y, box.center_se3.z) == (10.0, 20.0, 1.0)
