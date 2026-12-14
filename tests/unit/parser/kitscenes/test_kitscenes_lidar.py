"""KITScenes: the column and the return of every point of the organized clouds, and the model of the roof lidar."""

import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from py123d.datatypes.sensors.lidar import LidarFeature, LidarScanPattern
from py123d.parser.kitscenes.kitscenes_parser import _get_kitscenes_lidar_model
from py123d.parser.kitscenes.kitscenes_sensor_io import (
    _organized_cloud_columns,
    load_kitscenes_lidar_timestamps_us,
    load_kitscenes_point_cloud_data_from_path,
)


def _write_sweep(scene_dir, lidar_name, ring, sensor_specific_data, width, height, valid):
    """A sweep with points at (i + 1, 0, 0) (5 mm units), or at the origin where ``valid`` is false."""
    count = len(ring)
    x = np.where(valid, np.arange(count) + 1, 0).astype(np.int32)
    table = pa.table(
        {
            "x": x,
            "y": np.zeros(count, dtype=np.int32),
            "z": np.zeros(count, dtype=np.int32),
            "reflectivity": np.full(count, 0.5, dtype=np.float32),
            "timestamp": 100.0 + np.arange(count) * 1e-6,
            "ring": ring.astype(np.uint8),
            "sensor_specific_data": sensor_specific_data.astype(np.uint16),
        }
    )
    table = table.replace_schema_metadata(
        {"pcl_width": str(width), "pcl_height": str(height), "discretization_resolution": "0.005"}
    )
    (scene_dir / lidar_name).mkdir(parents=True, exist_ok=True)
    (scene_dir / "calibration").mkdir(exist_ok=True)
    calibration_path = scene_dir / "calibration" / "calib.json"
    calibration = json.loads(calibration_path.read_text()) if calibration_path.exists() else {}
    calibration[lidar_name] = {"T_to_reference": np.eye(4).tolist()}
    calibration_path.write_text(json.dumps(calibration))
    path = scene_dir / lidar_name / "0000000000.parquet"
    pq.write_table(table, path)
    return path


def test_ring_major_layout():
    # The roof lidar: ring by ring, 2 rings x 3 columns.
    ring = np.array([0, 0, 0, 1, 1, 1])
    column, return_index = _organized_cloud_columns(ring, 2, 3, None)
    assert column.tolist() == [0, 1, 2, 0, 1, 2] and return_index is None


def test_firing_major_layout_with_second_returns():
    # A corner lidar: firing by firing (2 rings), first and second return of every firing in turn.
    ring = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    second = np.array([0, 0, 1, 1, 0, 0, 1, 1]) << 8
    column, return_index = _organized_cloud_columns(ring, 2, 4, second)
    assert column.tolist() == [0, 0, 0, 0, 1, 1, 1, 1]
    assert return_index.tolist() == [0, 0, 1, 1, 0, 0, 1, 1]


def test_invalid_returns_do_not_break_the_return_layout():
    ring = np.array([0, 1, 0, 1])
    # The second return of ring 1 is missing and has no flag.
    second = np.array([0, 0, 1 << 8, 0])
    valid = np.array([True, True, True, False])
    column, _ = _organized_cloud_columns(ring, 2, 2, second, valid)
    assert column.tolist() == [0, 0, 0, 0]


def test_unorganized_cloud_has_no_column():
    column, return_index = _organized_cloud_columns(np.zeros(5), 1, 5, np.zeros(5))
    assert column is None and return_index is None


def test_loader_keeps_column_and_return_of_a_corner_lidar(tmp_path):
    ring = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    second = (np.array([0, 0, 1, 1, 0, 0, 1, 1]) << 8) | 3  # the low bits carry other flags
    valid = np.array([True, True, True, False, True, True, True, True])
    path = _write_sweep(tmp_path, "lidar_corner_left", ring, second, 4, 2, valid)
    xyz, features = load_kitscenes_point_cloud_data_from_path(path)
    assert len(xyz) == 7
    assert features[LidarFeature.CHANNEL.serialize()].tolist() == [0, 1, 0, 0, 1, 0, 1]
    assert features[LidarFeature.COLUMN.serialize()].tolist() == [0, 0, 0, 1, 1, 1, 1]
    assert features[LidarFeature.RETURN_INDEX.serialize()].tolist() == [0, 0, 1, 0, 0, 1, 1]


def test_loader_drops_second_returns_that_repeat_the_first(tmp_path):
    """A Hesai lidar repeats the first return as the second return of a firing with one echo; the copy is dropped, a
    real second echo is kept."""
    ring = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    second = np.array([0, 0, 1, 1, 0, 0, 1, 1]) << 8
    path = _write_sweep(tmp_path, "lidar_corner_left", ring, second, 4, 2, np.ones(8, dtype=bool))
    table = pq.read_table(path)
    columns = {name: table.column(name).to_numpy().copy() for name in table.column_names}
    # Firing 0: both second returns repeat their first return. Firing 1: ring 0 has a second echo, ring 1 repeats.
    for copy_row, first_row in [(2, 0), (3, 1), (7, 5)]:
        for name in ("x", "y", "z", "reflectivity", "timestamp"):
            columns[name][copy_row] = columns[name][first_row]
    pq.write_table(pa.table(columns).replace_schema_metadata(table.schema.metadata), path)
    xyz, features = load_kitscenes_point_cloud_data_from_path(path)
    assert len(xyz) == 5
    assert features[LidarFeature.CHANNEL.serialize()].tolist() == [0, 1, 0, 1, 0]
    assert features[LidarFeature.COLUMN.serialize()].tolist() == [0, 0, 1, 1, 1]
    assert features[LidarFeature.RETURN_INDEX.serialize()].tolist() == [0, 0, 0, 0, 1]
    assert len(load_kitscenes_lidar_timestamps_us(path)) == 5


def test_loader_of_the_vls128_has_no_return(tmp_path):
    ring = np.repeat(np.arange(2), 1708)
    path = _write_sweep(tmp_path, "lidar_top", ring, np.zeros(len(ring)), 1708, 2, np.ones(len(ring), dtype=bool))
    _, features = load_kitscenes_point_cloud_data_from_path(path)
    assert features[LidarFeature.COLUMN.serialize()][:3].tolist() == [0, 1, 2]
    assert LidarFeature.RETURN_INDEX.serialize() not in features


def test_roof_lidar_model_follows_the_scene(tmp_path):
    vls_scene, ot_scene = tmp_path / "vls", tmp_path / "ot"
    _write_sweep(vls_scene, "lidar_top", np.repeat(np.arange(2), 1708), np.zeros(3416), 1708, 2, np.ones(3416, bool))
    _write_sweep(ot_scene, "lidar_top", np.repeat(np.arange(2), 3600), np.zeros(7200), 3600, 2, np.ones(7200, bool))
    assert _get_kitscenes_lidar_model(vls_scene, "lidar_top").model_name == "Velodyne VLS-128"
    model = _get_kitscenes_lidar_model(ot_scene, "lidar_top")
    assert model.model_name == "Hesai OT128" and model.num_lasers == 128
    assert model.scan_pattern == LidarScanPattern.SPINNING
    assert _get_kitscenes_lidar_model(vls_scene, "lidar_front").scan_pattern == LidarScanPattern.RASTER
    # A layout that is neither: no lidar model rather than a wrong one.
    odd_scene = tmp_path / "odd"
    _write_sweep(odd_scene, "lidar_top", np.repeat(np.arange(2), 1000), np.zeros(2000), 1000, 2, np.ones(2000, bool))
    assert _get_kitscenes_lidar_model(odd_scene, "lidar_top") is None
