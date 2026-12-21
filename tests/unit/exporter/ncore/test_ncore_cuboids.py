"""Which boxes of a log the exporter writes, and that every option can be set from the command line."""

from dataclasses import fields
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("ncore", reason="the NCore exporter needs the 'ncore' extra")

import hydra  # noqa: E402
from hydra import compose, initialize_config_module  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

import py123d.script  # noqa: E402
from py123d.api.scene.arrow.arrow_scene_api import ArrowSceneAPI  # noqa: E402
from py123d.api.scene.arrow.modalities.arrow_box_detections_se3 import ArrowBoxDetectionsSE3Writer  # noqa: E402
from py123d.datatypes import Timestamp  # noqa: E402
from py123d.datatypes.detections.box_detections import (  # noqa: E402
    BoxDetectionAttributes,
    BoxDetectionSE3,
    BoxDetectionsSE3,
)
from py123d.datatypes.detections.box_detections_metadata import BoxDetectionsSE3Metadata  # noqa: E402
from py123d.exporter.ncore.ncore_exporter import (  # noqa: E402
    NUREC_CLASS_NAMES,
    NCoreExportConfig,
    _cuboid_observations,
)
from py123d.geometry.bounding_box import BoundingBoxSE3  # noqa: E402
from py123d.geometry.pose import PoseSE3  # noqa: E402
from py123d.parser.registry import NuScenesBoxDetectionLabel as Label  # noqa: E402

from ...api.scene.conftest import make_ego_metadata, make_log_metadata, write_ego_arrow, write_sync_arrow  # noqa: E402

NUM_ROWS, TIMESTEP_US = 3, 1_000_000
#: token -> label and the x position in each of the three box frames (None: not seen)
TRACKS = {
    "parked_bicycle": (Label.VEHICLE_BICYCLE, [5.0, 5.0, 5.4]),
    "ridden_bicycle": (Label.VEHICLE_BICYCLE, [5.0, 6.5, 5.0]),  # ends where it started
    "parked_motorcycle": (Label.VEHICLE_MOTORCYCLE, [8.0, 8.0, 8.0]),
    "parked_car": (Label.VEHICLE_CAR, [9.0, 9.0, 9.0]),
    "briefly_seen_bicycle": (Label.VEHICLE_BICYCLE, [None, None, 3.0]),  # one box: parked or not, nobody knows
}


def _exported_tracks(tmp_path: Path, config: NCoreExportConfig) -> set:
    log_dir = tmp_path / "test-dataset_train" / "log_001"
    log_dir.mkdir(parents=True)
    ego_metadata, metadata = make_ego_metadata(), BoxDetectionsSE3Metadata(box_detection_label_class=Label)
    write_ego_arrow(log_dir, NUM_ROWS, TIMESTEP_US, ego_metadata)
    rows = {ego_metadata.modality_key: list(range(NUM_ROWS))}
    write_sync_arrow(log_dir, NUM_ROWS, TIMESTEP_US, make_log_metadata(), rows)
    writer = ArrowBoxDetectionsSE3Writer(log_dir=log_dir, metadata=metadata)
    for row in range(NUM_ROWS):
        boxes = [
            BoxDetectionSE3(
                BoxDetectionAttributes(label, token),
                BoundingBoxSE3(PoseSE3(x[row], 0.0, 0.0, 1.0, 0.0, 0.0, 0.0), 2.0, 1.0, 1.5),
            )
            for token, (label, x) in TRACKS.items()
            if x[row] is not None
        ]
        writer.write_modality(BoxDetectionsSE3(boxes, Timestamp.from_us(row * TIMESTEP_US), metadata))
    writer.close()
    interval = (0, NUM_ROWS * TIMESTEP_US)
    return {o.track_id for o in _cuboid_observations(ArrowSceneAPI(log_dir), log_dir, interval, np.eye(4), config)}


def test_parked_two_wheelers_stay_in_the_background(tmp_path: Path):
    assert _exported_tracks(tmp_path, NCoreExportConfig()) == {"ridden_bicycle", "parked_car", "briefly_seen_bicycle"}


def test_two_wheelers_seen_for_less_than_the_minimum_time_are_kept(tmp_path: Path):
    config = NCoreExportConfig(parked_two_wheeler_min_s=2.5)  # the boxes span 2 s
    assert _exported_tracks(tmp_path, config) == set(TRACKS)


def test_parked_two_wheelers_are_exported_on_request(tmp_path: Path):
    assert _exported_tracks(tmp_path, NCoreExportConfig(parked_two_wheeler_m=None)) == set(TRACKS)


def test_the_options_hold_no_values_of_one_camera_system():
    assert NCoreExportConfig().rolling_shutter_us == 0  # a global shutter, unless the caller knows better


def test_every_option_is_in_the_command_s_config():
    config = OmegaConf.load(
        Path(py123d.script.__file__).parent / "config/export_ncore/default_export_ncore.yaml"
    ).config
    assert {key for key in config if not key.startswith("_")} == {field.name for field in fields(NCoreExportConfig)}
    assert OmegaConf.to_container(config.cuboid_class_names) == NUREC_CLASS_NAMES


def test_a_class_name_added_on_the_command_line_keeps_the_others():
    overrides = ["log_dir=log", "output_dir=out", "+config.cuboid_class_names.parked_two_wheeler=parked_two_wheeler"]
    with initialize_config_module(config_module="py123d.script.config.export_ncore", version_base=None):
        config = hydra.utils.instantiate(compose(config_name="default_export_ncore", overrides=overrides).config)
    assert config.cuboid_class_names == {**NUREC_CLASS_NAMES, "parked_two_wheeler": "parked_two_wheeler"}
