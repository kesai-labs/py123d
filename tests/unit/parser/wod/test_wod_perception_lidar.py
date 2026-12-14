"""The Waymo loader keeps the range image row and column of every point as CHANNEL and COLUMN."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("tensorflow")


@pytest.fixture(autouse=True)
def _waymo_protos():
    """The Waymo protos, loaded in the order of their dependencies (as the parser does) before the loader module."""
    from py123d.parser.wod.wod_perception_parser import _lazy_import_tf_and_pb2

    _lazy_import_tf_and_pb2()


def _range_image(ranges: np.ndarray):
    """A range image with the range in channel 0 and a second channel (the intensity)."""
    values = np.stack([ranges, np.ones_like(ranges)], axis=-1).astype(np.float32)
    return SimpleNamespace(data=values.reshape(-1).tolist(), shape=SimpleNamespace(dims=list(values.shape)))


def test_range_image_pixels_follow_the_devkit_order():
    from py123d.datatypes.sensors.lidar import LidarID
    from py123d.parser.wod.wod_perception_sensor_io import _range_image_pixels_of_points

    # The calibrations come unsorted; the devkit iterates them sorted by name (TOP = 1, FRONT = 2).
    frame = SimpleNamespace(
        context=SimpleNamespace(laser_calibrations=[SimpleNamespace(name=2), SimpleNamespace(name=1)])
    )
    top = np.array([[0.0, 5.0, 0.0], [7.0, 0.0, 8.0]])
    front = np.array([[0.0, 0.0], [0.0, 3.0]])
    range_images = {1: [_range_image(top)], 2: [_range_image(front)]}
    lidar_ids, rows, columns = _range_image_pixels_of_points(frame, range_images)
    assert lidar_ids.tolist() == [int(LidarID.LIDAR_TOP)] * 3 + [int(LidarID.LIDAR_FRONT)]
    assert rows.tolist() == [0, 1, 1, 1]
    assert columns.tolist() == [1, 0, 2, 1]
    assert rows.dtype == np.uint8 and columns.dtype == np.uint16


def _frame(top_ranges: np.ndarray, top_intensities: np.ndarray, front_ranges: np.ndarray):
    """A Waymo frame with the first-return range images of TOP (with its beam inclinations and pixel poses) and FRONT
    (with the smallest and largest inclination only), every lidar at the vehicle origin, as the devkit reads them."""
    import zlib

    from py123d.parser.wod.waymo_open_dataset.protos import dataset_pb2

    identity = np.eye(4).reshape(-1).tolist()

    def compressed(matrix, values: np.ndarray) -> bytes:
        matrix.data.extend(values.reshape(-1).tolist())
        matrix.shape.dims.extend(values.shape)
        return zlib.compress(matrix.SerializeToString())

    frame = dataset_pb2.Frame()
    frame.pose.transform.extend(identity)
    top = frame.context.laser_calibrations.add(name=dataset_pb2.LaserName.TOP)
    top.beam_inclinations.extend(np.radians(np.linspace(-15.0, 2.0, top_ranges.shape[0])).tolist())
    top.extrinsic.transform.extend(identity)
    front = frame.context.laser_calibrations.add(
        name=dataset_pb2.LaserName.FRONT, beam_inclination_min=np.radians(-60.0), beam_inclination_max=np.radians(30.0)
    )
    front.extrinsic.transform.extend(identity)
    for name, ranges, intensities in (
        (dataset_pb2.LaserName.FRONT, front_ranges, np.full_like(front_ranges, 0.25)),
        (dataset_pb2.LaserName.TOP, top_ranges, top_intensities),
    ):
        laser = frame.lasers.add(name=name)
        # Range, intensity, elongation and the no-label-zone flag of every pixel.
        values = np.stack([ranges, intensities, np.full_like(ranges, 0.5), np.zeros_like(ranges)], axis=-1)
        laser.ri_return1.range_image_compressed = compressed(dataset_pb2.MatrixFloat(), values)
        shape = ranges.shape + (6,)
        laser.ri_return1.camera_projection_compressed = compressed(dataset_pb2.MatrixInt32(), np.zeros(shape, int))
        if name == dataset_pb2.LaserName.TOP:
            laser.ri_return1.range_image_pose_compressed = compressed(dataset_pb2.MatrixFloat(), np.zeros(shape))
    return frame


def test_loader_on_a_devkit_frame():
    """The full loader on a frame read by the devkit: every point keeps the row and column of its pixel, row 0 is the
    highest beam, and an intensity above 1 is clipped to 255 (a plain cast to uint8 wrapped it around)."""
    from py123d.datatypes.sensors.lidar import LIDAR_FEATURE_DTYPES, LidarFeature, LidarID
    from py123d.parser.wod.wod_perception_sensor_io import load_wod_perception_point_cloud_data_from_frame

    top_ranges = np.array([[10.0, 0.0, 12.0], [0.0, 20.0, 0.0], [30.0, 31.0, -1.0], [5.0, 0.0, 6.0]])
    top_intensities = np.array([[0.5, 0.0, 1.0], [0.0, 1.5, 0.0], [40.0, 10000.0, 0.0], [0.0, 0.0, 0.002]])
    front_ranges = np.array([[0.0, 3.0], [4.0, 0.0], [0.0, 0.0]])
    xyz, features = load_wod_perception_point_cloud_data_from_frame(_frame(top_ranges, top_intensities, front_ranges))

    assert xyz.shape == (9, 3)
    for key, values in features.items():
        assert values.dtype == LIDAR_FEATURE_DTYPES[LidarFeature.deserialize(key)], key
    ids = features[LidarFeature.IDS.serialize()]
    assert ids.tolist() == [int(LidarID.LIDAR_TOP)] * 7 + [int(LidarID.LIDAR_FRONT)] * 2
    rows, columns = features[LidarFeature.CHANNEL.serialize()], features[LidarFeature.COLUMN.serialize()]
    assert rows.tolist() == [0, 0, 1, 2, 2, 3, 3, 0, 1]
    assert columns.tolist() == [0, 2, 1, 0, 1, 0, 2, 1, 0]
    np.testing.assert_allclose(features[LidarFeature.RANGE.serialize()], top_ranges[top_ranges > 0].tolist() + [3, 4])
    assert features[LidarFeature.INTENSITY.serialize()][:7].tolist() == [127, 255, 255, 255, 255, 0, 0]
    # The elevation of every point of TOP is the inclination of its row; row 0 is the highest (2 degrees).
    top = ids == int(LidarID.LIDAR_TOP)
    elevation = np.degrees(np.arcsin(xyz[top, 2] / np.linalg.norm(xyz[top], axis=1)))
    np.testing.assert_allclose(elevation, np.linspace(2.0, -15.0, 4)[rows[top]], atol=1e-3)
    # FRONT: the rows evenly between its smallest and largest inclination, row 0 the highest.
    front = ~top
    elevation = np.degrees(np.arcsin(xyz[front, 2] / np.linalg.norm(xyz[front], axis=1)))
    np.testing.assert_allclose(elevation, (30.0 - 90.0 * (np.arange(3) + 0.5) / 3)[rows[front]], atol=1e-3)
