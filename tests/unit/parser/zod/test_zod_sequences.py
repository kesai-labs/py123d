from pathlib import Path

import pytest

from py123d.datatypes import BoxDetectionsSE3
from py123d.parser.base_dataset_parser import ParsedCamera, ParsedLidar
from py123d.parser.zod.zod_parser import ZodParser

from .zod_fixtures import (
    CAMERA_TO_EGO,
    KEYFRAME_OFFSET_US,
    SCAN_PERIOD_US,
    T0_US,
    constant_velocity_pose,
    write_sequence,
    write_trainval,
    zod_object,
)


def _sequence_log_parser(tmp_path: Path):
    info = write_sequence(tmp_path, "000005", [zod_object("uuid-1", "Vehicle", "Car", location=[0.0, 15.0, -0.9])])
    write_trainval(tmp_path, "sequences", "mini", [info], [], [])
    (log_parser,) = ZodParser(splits=["zod-sequences-mini_train"], zod_data_root=tmp_path).get_log_parsers()
    assert log_parser.get_log_metadata().split == "zod-sequences-mini_train"
    return log_parser


def _of_type(modalities, cls):
    return [modality for modality in modalities if isinstance(modality, cls)]


def test_sync_rows_are_the_scans_with_the_nearest_image_and_the_boxes_at_the_keyframe(tmp_path: Path):
    rows = list(_sequence_log_parser(tmp_path).iter_modalities_sync())

    assert [row.timestamp.time_us for row in rows] == [
        T0_US + k * SCAN_PERIOD_US + KEYFRAME_OFFSET_US for k in range(9)
    ]
    assert [len(_of_type(row.modalities, BoxDetectionsSE3)) for row in rows] == [0, 0, 0, 0, 1, 0, 0, 0, 0]
    for row in rows:
        (camera,) = _of_type(row.modalities, ParsedCamera)  # 10.1 Hz images, each within 50 ms of its scan
        assert abs(camera.timestamp.time_us - row.timestamp.time_us) <= 50_000
    assert len({_of_type(row.modalities, ParsedCamera)[0].timestamp for row in rows}) == 9


def test_async_iteration_keeps_every_image(tmp_path: Path):
    modalities = list(_sequence_log_parser(tmp_path).iter_modalities_async())
    assert len(_of_type(modalities, ParsedLidar)) == 9
    cameras = _of_type(modalities, ParsedCamera)
    assert len(cameras) == 10
    # The camera pose is the ego pose at the image time with the camera extrinsic.
    expected = constant_velocity_pose(cameras[3].timestamp.time_us) @ CAMERA_TO_EGO
    assert cameras[3].camera_to_global_se3.transformation_matrix == pytest.approx(expected)
    assert "camera_front_blur" in str(cameras[3].relative_path)
