"""nuReasoning: the loader keeps the ring, the lidar, the range and the second-return flag of every point."""

import numpy as np

from py123d.datatypes.sensors.lidar import LidarFeature, LidarID
from py123d.parser.nureasoning.nureasoning_sensor_io import load_nureasoning_point_cloud_data_from_path

# The fields of the nuReasoning files, with a size and type of each as in the PCD header.
_FIELDS = [
    ("x", "<f4", 4, "F"),
    ("y", "<f4", 4, "F"),
    ("z", "<f4", 4, "F"),
    ("intensity", "<f4", 4, "F"),
    ("lidar_info", "u1", 1, "U"),
    ("ring", "u1", 1, "U"),
    ("azimuth", "<u2", 2, "U"),
    ("range", "<f4", 4, "F"),
    ("is_second_return", "u1", 1, "U"),
    ("lidar_confidence", "<u2", 2, "U"),
]


def _write_pcd(path, values):
    count = len(values["x"])
    records = np.zeros(count, dtype=[(name, dtype) for name, dtype, _, _ in _FIELDS])
    for name in records.dtype.names:
        records[name] = values[name]
    header = (
        "# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\n"
        f"FIELDS {' '.join(f[0] for f in _FIELDS)}\n"
        f"SIZE {' '.join(str(f[2]) for f in _FIELDS)}\n"
        f"TYPE {' '.join(f[3] for f in _FIELDS)}\n"
        f"COUNT {' '.join('1' for _ in _FIELDS)}\n"
        f"WIDTH {count}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {count}\nDATA binary\n"
    )
    path.write_bytes(header.encode("ascii") + records.tobytes())


def test_loader_keeps_range_and_second_returns(tmp_path):
    path = tmp_path / "sweep.pcd"
    _write_pcd(
        path,
        {
            "x": [1.0, 2.0, 3.0],
            "y": [0.0, 0.0, 0.0],
            "z": [0.0, 0.0, 0.0],
            "intensity": [10, 200, 255],
            "lidar_info": [0, 0, 1],
            "ring": [5, 5, 127],
            "azimuth": [0, 100, 35999],
            "range": [1.5, 2.5, np.nan],
            "is_second_return": [0, 1, 0],
            "lidar_confidence": [0, 0, 3],
        },
    )
    xyz, features = load_nureasoning_point_cloud_data_from_path(path)
    np.testing.assert_allclose(xyz[:, 0], [1, 2, 3])
    assert features[LidarFeature.CHANNEL.serialize()].tolist() == [5, 5, 127]
    assert features[LidarFeature.IDS.serialize()].tolist() == [int(LidarID.LIDAR_TOP)] * 2 + [int(LidarID.LIDAR_FRONT)]
    assert features[LidarFeature.RETURN_INDEX.serialize()].tolist() == [0, 1, 0]
    rng = features[LidarFeature.RANGE.serialize()]
    assert rng.dtype == np.float32 and rng[:2].tolist() == [1.5, 2.5] and np.isnan(rng[2])
