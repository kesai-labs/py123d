"""Tests of the corrections of the lidar metadata of the lead123d logs."""

import numpy as np
import pyarrow as pa

from py123d.api.utils.arrow_metadata_utils import add_metadata_to_arrow_schema, get_metadata_from_arrow_schema
from py123d.datatypes.sensors.lidar import LidarID, LidarMetadata
from py123d.geometry import PoseSE3
from py123d.parser.lead123d.lead123d_fixes import (
    LEAD123D_LIDAR_FILE,
    LEAD123D_LIDAR_XYZ,
    fix_lidar_metadata_of_logs,
    fixed_lidar_metadata,
)


def _lead_metadata() -> LidarMetadata:
    """The lidar metadata as LEAD writes it: the CARLA mounting position, yaw +90 degrees, the name str(enum)."""
    return LidarMetadata(
        lidar_name="LidarID.LIDAR_TOP",
        lidar_id=LidarID.LIDAR_TOP,
        lidar_to_imu_se3=PoseSE3(x=0.0, y=-0.0, z=2.5, qw=0.7071067811865476, qx=0.0, qy=0.0, qz=0.7071067811865475),
    )


def _write_log(log_dir, metadata: LidarMetadata) -> pa.Table:
    """A lidar file of three rows with the given metadata."""
    log_dir.mkdir(parents=True)
    table = pa.table(
        {
            "lidar.lidar_top.timestamp_us": pa.array([50000, 150000, 250000], type=pa.int64()),
            "lidar.lidar_top.end_timestamp_us": pa.array([50000, 150000, 250000], type=pa.int64()),
            "lidar.lidar_top.data": pa.array([b"a", b"bb", b"ccc"], type=pa.binary()),
        }
    )
    schema = add_metadata_to_arrow_schema(table.schema, metadata)
    with pa.OSFile(str(log_dir / LEAD123D_LIDAR_FILE), "wb") as sink:
        with pa.ipc.new_file(sink, schema) as writer:
            writer.write_table(table.replace_schema_metadata(schema.metadata))
    return table


def test_fixed_lidar_metadata():
    """The position of the points, the serialized name and the CARLA lidar model; the rotation is kept."""
    fixed = fixed_lidar_metadata(_lead_metadata())
    assert fixed is not None
    np.testing.assert_allclose(fixed.lidar_to_imu_se3.array[:3], LEAD123D_LIDAR_XYZ)
    np.testing.assert_allclose(fixed.lidar_to_imu_se3.array[3:], _lead_metadata().lidar_to_imu_se3.array[3:])
    assert fixed.lidar_name == "lidar_top"
    elevations = np.rad2deg(fixed.lidar_model.laser_elevations)
    assert len(elevations) == 64 and np.isclose(elevations[0], 10.0) and np.isclose(elevations[-1], -30.0)
    # Corrected metadata (or that of another position) is left alone.
    assert fixed_lidar_metadata(fixed) is None


def test_fix_lidar_metadata_of_logs(tmp_path):
    """The metadata of the file is corrected once, and the rows stay the same."""
    table = _write_log(tmp_path / "carla_train" / "Town01_log", _lead_metadata())
    assert fix_lidar_metadata_of_logs(tmp_path) == ["Town01_log"]
    path = tmp_path / "carla_train" / "Town01_log" / LEAD123D_LIDAR_FILE
    reader = pa.ipc.open_file(str(path))
    metadata = get_metadata_from_arrow_schema(reader.schema, LidarMetadata)
    np.testing.assert_allclose(metadata.lidar_to_imu_se3.array[:3], LEAD123D_LIDAR_XYZ)
    assert metadata.lidar_model is not None
    assert reader.read_all().replace_schema_metadata(None).equals(table)
    assert fix_lidar_metadata_of_logs(tmp_path) == []


def test_a_broken_log_does_not_stop_the_others(tmp_path):
    """A lidar file that cannot be read is skipped with a warning; the other logs are still corrected."""
    broken = tmp_path / "carla_train" / "Town01_broken"
    broken.mkdir(parents=True)
    (broken / LEAD123D_LIDAR_FILE).write_bytes(b"not an arrow file")
    _write_log(tmp_path / "carla_train" / "Town02_log", _lead_metadata())
    assert fix_lidar_metadata_of_logs(tmp_path) == ["Town02_log"]
    assert not list(tmp_path.rglob("*.tmp"))
