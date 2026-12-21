"""Every parser puts the :class:`LidarModel` of its lidars into the :class:`LidarMetadata` it builds: the builder of
the lidar metadata of every parser, on minimal synthetic input (or a mocked reader), gives the model name, the scan
pattern and the number of lasers. The codec per lidar picks the codec of a lidar from this model.

The models themselves (the constants of the parsers) are tested in ``test_lidar_models.py``."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from py123d.datatypes.sensors.lidar import LidarID, LidarMergedMetadata, LidarScanPattern
from py123d.geometry import PoseSE3

SPINNING, RASTER = LidarScanPattern.SPINNING, LidarScanPattern.RASTER


def _models(metadata) -> dict:
    """Lidar id -> (model name, scan pattern, number of lasers) of every lidar of the metadata."""
    items = dict(metadata).items() if isinstance(metadata, (LidarMergedMetadata, dict)) else metadata.items()
    out = {}
    for key, lidar_metadata in items:
        model = lidar_metadata.lidar_model
        assert model is not None, f"No lidar model for {key}"
        out[key] = (model.model_name, model.scan_pattern, model.num_lasers)
    return out


def test_av2(tmp_path):
    from py123d.parser.av2.av2_sensor_parser import _get_av2_lidar_merged_metadata

    (tmp_path / "calibration").mkdir()
    pose = {"qw": 1.0, "qx": 0.0, "qy": 0.0, "qz": 0.0, "tx_m": 1.3, "ty_m": 0.0, "tz_m": 1.9}
    pd.DataFrame([{"sensor_name": "up_lidar", **pose}, {"sensor_name": "down_lidar", **pose}]).to_feather(
        tmp_path / "calibration" / "egovehicle_SE3_sensor.feather"
    )
    models = _models(_get_av2_lidar_merged_metadata(tmp_path))
    assert models == {
        LidarID.LIDAR_TOP: ("Velodyne VLP-32C", SPINNING, 32),
        LidarID.LIDAR_DOWN: ("Velodyne VLP-32C", SPINNING, 32),
    }


def test_nuscenes():
    pytest.importorskip("nuscenes")
    extraction = pytest.importorskip("py123d.parser.nuscenes.utils.nuscenes_extraction")
    tables = {
        ("sample", "first"): {"data": {"LIDAR_TOP": "sweep"}},
        ("sample_data", "sweep"): {"calibrated_sensor_token": "calibration"},
        ("calibrated_sensor", "calibration"): {"rotation": [1.0, 0.0, 0.0, 0.0], "translation": [0.9, 0.0, 1.8]},
    }
    nusc = SimpleNamespace(get=lambda table, token: tables[(table, token)])
    metadata = extraction.get_nuscenes_lidar_merged_metadata(nusc, {"first_sample_token": "first"})
    assert _models(metadata) == {LidarID.LIDAR_TOP: ("Velodyne HDL-32E", SPINNING, 32)}


def _nuplan_models() -> dict:
    return {
        LidarID.LIDAR_TOP: ("Hesai Pandar40P", SPINNING, 40),
        LidarID.LIDAR_SIDE_LEFT: ("Hesai Pandar40P", SPINNING, 40),
        LidarID.LIDAR_SIDE_RIGHT: ("Hesai Pandar40P", SPINNING, 40),
        LidarID.LIDAR_BACK: ("Hesai Pandar20P", SPINNING, 20),
        LidarID.LIDAR_FRONT: ("Hesai Pandar20P", SPINNING, 20),
    }


def test_nuplan(tmp_path):
    pytest.importorskip("nuplan")
    parser = pytest.importorskip("py123d.parser.nuplan.nuplan_parser")
    (tmp_path / "log_001" / "MergedPointCloud").mkdir(parents=True)
    assert _models(parser._get_nuplan_lidar_merged_metadata(tmp_path, "log_001")) == _nuplan_models()
    assert len(parser._get_nuplan_lidar_merged_metadata(tmp_path, "log_without_lidar")) == 0


def test_nuplan_tar():
    pytest.importorskip("nuplan")
    parser = pytest.importorskip("py123d.parser.nuplan.nuplan_tar_parser")
    metadata = parser.NuplanTarLogParser._get_lidar_merged_metadata(None, {"MergedPointCloud", "CAM_F0"})
    assert _models(metadata) == _nuplan_models()


def test_griffin(monkeypatch, tmp_path):
    from py123d.parser.griffin import griffin_parser

    monkeypatch.setattr(griffin_parser, "sensor_to_ego_pose_se3", lambda calib_dir, sensor: PoseSE3.identity())
    handle = SimpleNamespace(_calib_dir=tmp_path)
    metadata = griffin_parser.GriffinLogParser._build_lidar_merged_metadata(handle)
    assert _models(metadata) == {LidarID.LIDAR_TOP: ("CARLA ray-cast lidar (80 beams)", SPINNING, 80)}


def test_kitti360(monkeypatch):
    from py123d.parser.kitti360 import kitti360_parser

    monkeypatch.setattr(kitti360_parser, "get_kitti360_lidar_extrinsic", lambda calibration_root: np.eye(4))
    metadata = kitti360_parser._get_kitti360_lidar_merged_metadata({kitti360_parser.DIR_CALIB: None})
    assert _models(metadata) == {LidarID.LIDAR_TOP: ("Velodyne HDL-64E", SPINNING, 64)}


def test_nureasoning():
    from py123d.parser.nureasoning.nureasoning_parser import _get_nureasoning_lidar_merged_metadata

    models = _models(_get_nureasoning_lidar_merged_metadata())
    assert len(models) == 5
    for name, pattern, num_lasers in models.values():
        assert "nuReasoning lidar" in name and pattern == SPINNING and num_lasers == 128


def test_ncore(monkeypatch):
    """The NCore clip context, with the readers of nvidia-ncore mocked: the model of the roof lidar has the row
    elevations of the intrinsics of the clip."""
    from py123d.parser.ncore import ncore_parser

    elevations = np.linspace(0.3, -0.4, 128)
    readers = {
        "poses": SimpleNamespace(
            get_dynamic_pose=lambda source, target: (np.eye(4)[None], np.zeros(1, dtype=np.int64)),
            get_static_poses=lambda: [
                ((ncore_parser.NCORE_LIDAR_SENSOR_ID, ncore_parser.NCORE_RIG_FRAME_ID), np.eye(4))
            ],
        ),
        "intrinsics": SimpleNamespace(
            get_lidar_model_parameters=lambda sensor_id: SimpleNamespace(row_elevations_rad=elevations)
        ),
        "lidar": SimpleNamespace(frames_timestamps_us=np.array([[0, 100_000]])),
    }

    class _SequenceReader:
        generic_meta_data = {}

        def __init__(self, paths):
            pass

        def open_component_readers(self, component):
            return {"component": readers[component]} if component in readers else {}

    components = [SimpleNamespace(Reader=name) for name in ("poses", "intrinsics", "cuboids", "lidar", "camera")]
    monkeypatch.setattr(ncore_parser, "_import_ncore_v4", lambda: (_SequenceReader, *components))
    monkeypatch.setattr(ncore_parser, "_build_ego_state_metadata_from_manifest", lambda meta: None)
    context = ncore_parser._open_clip_context("clip.json")
    assert _models(context.lidar_merged_metadata) == {
        LidarID.LIDAR_TOP: ("NVIDIA Hyperion roof lidar lidar_top_360fov (model not published)", SPINNING, 128)
    }
    model = context.lidar_merged_metadata[LidarID.LIDAR_TOP].lidar_model
    np.testing.assert_allclose(model.laser_elevations, elevations)


def test_physical_ai_av(tmp_path):
    from py123d.parser.physical_ai_av.physical_ai_av_parser import _get_lidar_metadata

    folder = tmp_path / "calibration" / "sensor_extrinsics"
    folder.mkdir(parents=True)
    index = pd.MultiIndex.from_tuples([("clip", "lidar_top_360fov")], names=["clip_id", "sensor_name"])
    pose = {"qx": [0.0], "qy": [0.0], "qz": [0.0], "qw": [1.0], "x": [1.0], "y": [0.0], "z": [2.0]}
    pd.DataFrame(pose, index=index).to_parquet(folder / "sensor_extrinsics.chunk_0003.parquet")
    # Without lidar intrinsics: the 128 lasers of the Hyperion lidar, without elevations.
    assert _models(_get_lidar_metadata(tmp_path, "clip", 3)) == {
        LidarID.LIDAR_TOP: ("NVIDIA Hyperion roof lidar lidar_top_360fov (model not published)", SPINNING, 128)
    }
    # With them: the row elevations of the clip.
    folder = tmp_path / "calibration" / "lidar_intrinsics"
    folder.mkdir(parents=True)
    parameters = {"row_elevations_rad": [0.1, 0.0, -0.1]}
    pd.DataFrame(
        {"model_type": ["row-offset-spinning"], "model_parameters": [json.dumps(parameters)]}, index=index
    ).to_parquet(folder / "lidar_intrinsics.chunk_0003.parquet")
    metadata = _get_lidar_metadata(tmp_path, "clip", 3)
    assert _models(metadata) == {
        LidarID.LIDAR_TOP: ("NVIDIA Hyperion roof lidar lidar_top_360fov (model not published)", SPINNING, 3)
    }


def test_truckdrive(monkeypatch, tmp_path):
    """The log parser of a scene, with the calibration mocked: the joined Aevas (raster, with the pose of every
    sensor) and the Ousters (spinning, 128 lasers)."""
    from py123d.parser.truckdrive import truckdrive_log_parser as module
    from py123d.parser.truckdrive.truckdrive_constants import AEVA_LIDAR_ID, AEVA_SENSOR_FRAMES

    class _TransformTree:
        def __init__(self, path):
            pass

        def lookup(self, source, target):
            return PoseSE3.identity()

    monkeypatch.setattr(module, "TransformTree", _TransformTree)
    monkeypatch.setattr(module, "load_gt_trajectory", lambda path: {})
    monkeypatch.setattr(module, "build_sync_file_index", lambda folder, extensions: {})
    monkeypatch.setattr(module, "discover_camera_names", lambda scene_dir: [])
    monkeypatch.setattr(module, "discover_ouster_names", lambda scene_dir: ["forward_center", "sideward_left", "x"])
    monkeypatch.setattr(module.TruckDriveLogParser, "_build_ego_metadata", lambda self: None)
    (tmp_path / "scene_1_1").mkdir()
    parser = module.TruckDriveLogParser(tmp_path, "scene_1_1", "truckdrive_train")
    assert _models(parser._ouster_lidar_metadata) == {
        "forward_center": ("Ouster OS1-128", SPINNING, 128),
        "sideward_left": ("Ouster OS0-128", SPINNING, 128),
    }
    aeva = parser._aeva_lidar_metadata
    assert aeva.lidar_id == AEVA_LIDAR_ID
    assert _models({"aeva": aeva}) == {"aeva": ("Aeva Aeries II", RASTER, None)}
    assert set(aeva.sensors_to_imu_se3) == set(AEVA_SENSOR_FRAMES)


def test_roadwork4d(tmp_path):
    """ROADWork4D: the depth point cloud of the camera has a model that does not spin (not a lidar)."""
    from py123d.parser.base_dataset_parser import ParsedLidar
    from py123d.parser.roadwork4d.roadwork4d_parser import ROADWork4DLogParser

    name = "boston_" + "a" * 32 + "_000000_00000_snippet"
    core = tmp_path / "core" / name
    core.mkdir(parents=True)
    intrinsics = dict(fx=900, fy=900, cx=600, cy=400)
    manifest = {
        "source_fps": 5,
        "image": {"width": 1200, "height": 800},
        "cameras": {"pinhole": {"intrinsics": intrinsics}, "simple_radial": {"intrinsics": {**intrinsics, "k1": 0.1}}},
        "ground_plane_ecef": [1, 0, 0, -6378137],
        "projection_origin": {"lat": 0, "lon": 0},
        "ego_vehicle": dict(
            length_m=4.7, width_m=1.8, height_m=1.4, wheelbase_m=2.7, camera_height_m=1.5, front_bumper_offset_m=2.3
        ),
        "categories": [],
    }
    (core / "manifest.json").write_text(json.dumps(manifest))
    pose = {"translation": [6378139, 0, 0], "rotation_wxyz": [1, 0, 0, 0]}
    frames = [
        {"frame_id": i, "timestamp_s": 5.0 + 0.2 * i, "pose_ecef": pose, "pose_enu_vehicle": pose, "annotations": []}
        for i in range(2)
    ]
    (core / "frames.json").write_text(json.dumps({"frames": frames}))
    (core / "tracks.json").write_text(json.dumps({"instances": {}}))
    (tmp_path / "depth" / name).mkdir(parents=True)
    (tmp_path / "depth" / name / "depth.h5").touch()
    parser = ROADWork4DLogParser(tmp_path, name, "roadwork4d_train", False, True, False)
    sync = next(iter(parser.iter_modalities_sync()))
    lidars = [modality for modality in sync.modalities if isinstance(modality, ParsedLidar)]
    assert len(lidars) == 1
    model = lidars[0].metadata.lidar_model
    assert (model.model_name, model.scan_pattern, model.num_lasers) == (
        "pseudo lidar from camera depth",
        LidarScanPattern.UNKNOWN,
        None,
    )


def test_kitscenes_lidars_around_the_car(tmp_path):
    """The six lidars around the car (the model of the roof lidar depends on the scene, see tests/unit/parser/kitscenes)."""
    from py123d.parser.kitscenes.kitscenes_parser import _load_lidar_metadatas

    calibration = tmp_path / "calibration" / "calib.json"
    calibration.parent.mkdir()
    names = ["lidar_corner_left", "lidar_corner_right", "lidar_front", "lidar_rear", "lidar_left", "lidar_right"]
    calibration.write_text(json.dumps({name: {"T_to_reference": np.eye(4).tolist()} for name in names}))
    models = _models(_load_lidar_metadatas(calibration))
    assert models["lidar_corner_left"] == models["lidar_corner_right"] == ("Hesai PandarXT-32", SPINNING, 32)
    for name in ("lidar_front", "lidar_rear", "lidar_left", "lidar_right"):
        assert models[name] == ("Seyond (model not published)", RASTER, None)


def test_pandaset():
    from py123d.parser.pandaset.utils.pandaset_constants import _build_pandaset_lidar_merged_metadata

    assert _models(_build_pandaset_lidar_merged_metadata()) == {
        LidarID.LIDAR_TOP: ("Hesai Pandar64", SPINNING, 64),
        LidarID.LIDAR_FRONT: ("Hesai PandarGT", RASTER, None),
    }


def test_once(tmp_path):
    """The ONCE log parser gives every sweep the merged metadata of the roof lidar."""
    from py123d.parser.once.utils.once_constants import ONCE_LIDAR_MERGED_METADATA

    assert _models(ONCE_LIDAR_MERGED_METADATA) == {
        LidarID.LIDAR_TOP: ("40-beam roof lidar (model not published)", SPINNING, 40)
    }


def test_zod():
    from py123d.parser.zod.utils.zod_utils import zod_lidar_merged_metadata

    assert _models(zod_lidar_merged_metadata(np.eye(4))) == {
        LidarID.LIDAR_TOP: ("Velodyne VLS-128", SPINNING, 128),
        LidarID.LIDAR_SIDE_RIGHT: ("Velodyne VLP-16", SPINNING, 16),
        LidarID.LIDAR_SIDE_LEFT: ("Velodyne VLP-16", SPINNING, 16),
    }


def test_wod_without_tensorflow():
    """The Waymo lidar metadata from the calibrations of the first frame (protobuf messages, here plain objects; no
    TensorFlow needed): TOP with its 64 beam inclinations, the others with 200 rows between their smallest and largest
    inclination."""
    from py123d.parser.wod.wod_perception_parser import _get_wod_perception_lidar_merged_metadata

    def calibration(name: int, inclinations=()):
        return SimpleNamespace(
            name=name,
            extrinsic=SimpleNamespace(transform=np.eye(4).reshape(-1).tolist()),
            beam_inclinations=list(inclinations),
            beam_inclination_min=-0.5,
            beam_inclination_max=0.3,
        )

    top = calibration(1, np.linspace(-0.3, 0.04, 64))
    frame = SimpleNamespace(context=SimpleNamespace(laser_calibrations=[top] + [calibration(k) for k in (2, 3, 4, 5)]))
    metadata = _get_wod_perception_lidar_merged_metadata(frame)
    models = _models(metadata)
    assert models[LidarID.LIDAR_TOP] == ("Waymo mid-range lidar (model not published)", SPINNING, 64)
    for lidar_id in (LidarID.LIDAR_FRONT, LidarID.LIDAR_SIDE_LEFT, LidarID.LIDAR_SIDE_RIGHT, LidarID.LIDAR_BACK):
        assert models[lidar_id] == ("Waymo short-range lidar (model not published)", SPINNING, 200)
    # Row 0 is the highest beam.
    assert metadata[LidarID.LIDAR_TOP].lidar_model.laser_elevations[0] == pytest.approx(0.04)
    assert metadata[LidarID.LIDAR_FRONT].lidar_model.laser_elevations[0] == pytest.approx(0.3 - 0.8 / 400)


def test_lead123d():
    from py123d.datatypes.sensors.lidar import LidarMetadata
    from py123d.parser.lead123d.lead123d_fixes import fixed_lidar_metadata

    written = LidarMetadata(
        lidar_name="LidarID.LIDAR_TOP",
        lidar_id=LidarID.LIDAR_TOP,
        lidar_to_imu_se3=PoseSE3(x=0.0, y=0.0, z=2.5, qw=0.7071068, qx=0.0, qy=0.0, qz=0.7071068),
    )
    assert _models({"top": fixed_lidar_metadata(written)}) == {
        "top": ("CARLA ray-cast lidar (64 channels, +10 to -30 degrees)", SPINNING, 64)
    }
