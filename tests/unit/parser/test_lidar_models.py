"""Every lidar of every parser has a :class:`LidarModel` with a model name, a scan pattern and, where known, the number
of lasers. The models built from the calibration of a log (PhysicalAI-AV, NCore) take the elevations from it."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from py123d.datatypes.sensors.lidar import LidarID, LidarModel, LidarScanPattern


def _check(model: LidarModel, name: str, pattern: LidarScanPattern, num_lasers):
    assert model.model_name == name
    assert model.scan_pattern == pattern
    assert model.num_lasers == num_lasers


def test_nuplan():
    from py123d.parser.nuplan.utils.nuplan_constants import NUPLAN_LIDAR_DICT, NUPLAN_LIDAR_MODELS

    assert set(NUPLAN_LIDAR_MODELS) == set(NUPLAN_LIDAR_DICT.values())
    for lidar_id in (LidarID.LIDAR_TOP, LidarID.LIDAR_SIDE_LEFT, LidarID.LIDAR_SIDE_RIGHT):
        _check(NUPLAN_LIDAR_MODELS[lidar_id], "Hesai Pandar40P", LidarScanPattern.SPINNING, 40)
    for lidar_id in (LidarID.LIDAR_FRONT, LidarID.LIDAR_BACK):
        _check(NUPLAN_LIDAR_MODELS[lidar_id], "Hesai Pandar20P", LidarScanPattern.SPINNING, 20)


def test_nureasoning():
    from py123d.parser.nureasoning.utils.nureasoning_constants import (
        NUREASONING_LIDAR_DICT,
        NUREASONING_LIDAR_MODELS,
    )

    assert set(NUREASONING_LIDAR_MODELS) == set(NUREASONING_LIDAR_DICT.values())
    for model in NUREASONING_LIDAR_MODELS.values():
        assert model.scan_pattern == LidarScanPattern.SPINNING and model.num_lasers == 128


def test_once_kitti360_griffin():
    from py123d.parser.griffin.utils.griffin_constants import GRIFFIN_LIDAR_MODEL
    from py123d.parser.kitti360.utils.kitti360_constants import KITTI360_LIDAR_MODEL
    from py123d.parser.once.utils.once_constants import ONCE_LIDAR_MERGED_METADATA

    _check(ONCE_LIDAR_MERGED_METADATA[LidarID.LIDAR_TOP].lidar_model, "40-beam roof lidar (model not published)",
           LidarScanPattern.SPINNING, 40)
    _check(KITTI360_LIDAR_MODEL, "Velodyne HDL-64E", LidarScanPattern.SPINNING, 64)
    _check(GRIFFIN_LIDAR_MODEL, "CARLA ray-cast lidar (80 beams)", LidarScanPattern.SPINNING, 80)


def test_pandaset():
    from py123d.parser.pandaset.utils.pandaset_constants import PANDASET_LIDAR_MERGED_METADATA

    top = PANDASET_LIDAR_MERGED_METADATA[LidarID.LIDAR_TOP].lidar_model
    _check(top, "Hesai Pandar64", LidarScanPattern.SPINNING, 64)
    _check(PANDASET_LIDAR_MERGED_METADATA[LidarID.LIDAR_FRONT].lidar_model, "Hesai PandarGT", LidarScanPattern.RASTER,
           None)


def test_zod():
    from py123d.parser.zod.utils.zod_utils import zod_lidar_merged_metadata

    metadata = zod_lidar_merged_metadata(np.eye(4))
    _check(metadata[LidarID.LIDAR_TOP].lidar_model, "Velodyne VLS-128", LidarScanPattern.SPINNING, 128)
    _check(metadata[LidarID.LIDAR_SIDE_LEFT].lidar_model, "Velodyne VLP-16", LidarScanPattern.SPINNING, 16)
    _check(metadata[LidarID.LIDAR_SIDE_RIGHT].lidar_model, "Velodyne VLP-16", LidarScanPattern.SPINNING, 16)


def test_kitscenes():
    from py123d.parser.kitscenes.kitscenes_constants import KITSCENES_LIDAR_MODELS, LIDAR_ID_MAPPING

    # The roof lidar depends on the scene (see tests/unit/parser/kitscenes); all others are fixed.
    assert set(KITSCENES_LIDAR_MODELS) == set(LIDAR_ID_MAPPING) - {"lidar_top"}
    _check(KITSCENES_LIDAR_MODELS["lidar_corner_left"], "Hesai PandarXT-32", LidarScanPattern.SPINNING, 32)
    _check(KITSCENES_LIDAR_MODELS["lidar_front"], "Seyond (model not published)", LidarScanPattern.RASTER, None)


def test_hyperion_lidar_model():
    from py123d.parser.physical_ai_av.utils.physical_ai_av_constants import hyperion_lidar_model

    model = hyperion_lidar_model([0.2, 0.1, -0.3])
    assert model.scan_pattern == LidarScanPattern.SPINNING and model.num_lasers == 3
    np.testing.assert_allclose(model.laser_elevations, [0.2, 0.1, -0.3])
    assert hyperion_lidar_model(None).num_lasers == 128
    assert hyperion_lidar_model(None).laser_elevations is None


def test_physical_ai_av_row_elevations(tmp_path):
    from py123d.parser.physical_ai_av.physical_ai_av_parser import _load_lidar_row_elevations

    folder = tmp_path / "calibration" / "lidar_intrinsics.offline"
    folder.mkdir(parents=True)
    index = pd.MultiIndex.from_tuples([("clip", "lidar_top_360fov")], names=["clip_id", "sensor_name"])
    parameters = {"row_elevations_rad": [0.25, 0.0, -0.25], "n_rows": 3}
    pd.DataFrame({"model_type": ["row-offset-spinning"], "model_parameters": [json.dumps(parameters)]},
                 index=index).to_parquet(folder / "lidar_intrinsics.offline.chunk_0003.parquet")
    assert _load_lidar_row_elevations(tmp_path, "clip", 3) == [0.25, 0.0, -0.25]
    assert _load_lidar_row_elevations(tmp_path, "other_clip", 3) is None
    assert _load_lidar_row_elevations(tmp_path, "clip", 4) is None


def test_ncore_lidar_model():
    from py123d.parser.ncore.utils.ncore_helper import get_ncore_lidar_model

    class _Reader:
        def __init__(self, parameters):
            self._parameters = parameters

        def get_lidar_model_parameters(self, sensor_id):
            if self._parameters is None:
                raise KeyError(sensor_id)
            return self._parameters

    model = get_ncore_lidar_model(_Reader(SimpleNamespace(row_elevations_rad=np.array([0.1, -0.1]))))
    np.testing.assert_allclose(model.laser_elevations, [0.1, -0.1])
    assert model.scan_pattern == LidarScanPattern.SPINNING
    assert get_ncore_lidar_model(_Reader(None)).num_lasers == 128


def test_waymo():
    pytest.importorskip("tensorflow")
    from py123d.parser.wod.wod_perception_parser import _lazy_import_tf_and_pb2
    from py123d.parser.wod.wod_perception_parser import _get_wod_perception_lidar_model

    _, dataset_pb2 = _lazy_import_tf_and_pb2()

    top = dataset_pb2.LaserCalibration(name=dataset_pb2.LaserName.TOP)
    top.beam_inclinations.extend(np.linspace(-0.3, 0.05, 64).tolist())
    model = _get_wod_perception_lidar_model(top)
    assert model.scan_pattern == LidarScanPattern.SPINNING and model.num_lasers == 64
    # Row 0 of the range image is the highest beam.
    assert model.laser_elevations[0] == pytest.approx(0.05) and model.laser_elevations[-1] == pytest.approx(-0.3)

    front = dataset_pb2.LaserCalibration(name=dataset_pb2.LaserName.FRONT, beam_inclination_min=-1.5,
                                         beam_inclination_max=0.5)
    model = _get_wod_perception_lidar_model(front)
    assert model.num_lasers == 200
    # The centres of 200 rows between the smallest and largest inclination, as the devkit computes them.
    assert model.laser_elevations[0] == pytest.approx(0.5 - 1.0 / 200)
    assert model.laser_elevations[-1] == pytest.approx(-1.5 + 1.0 / 200)
    assert "short-range" in model.model_name
