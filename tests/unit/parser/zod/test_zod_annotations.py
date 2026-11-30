from pathlib import Path

import numpy as np
import pytest

from py123d.datatypes import Camera, CustomModality
from py123d.datatypes.sensors.camera_segmentation_label import DefaultCameraSegmentationLabel
from py123d.parser.base_dataset_parser import ParsedCamera
from py123d.parser.camera_segmentation_registry import ZodCameraSegmentationLabel
from py123d.parser.zod.utils.zod_annotations import rasterize_zod_image_annotations
from py123d.parser.zod.zod_parser import ZodParser

from .zod_fixtures import (
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    KEYFRAME_OFFSET_US,
    SCAN_PERIOD_US,
    T0_US,
    write_frame,
    write_trainval,
    zod_object,
)

FULL_SCAN_INDICES = [2, 4, 6, 8, 10]


def _polygon(object_class, ring, key="class", holes=()):
    return {"geometry": {"type": "Polygon", "coordinates": [ring, *holes]}, "properties": {key: object_class}}


def test_the_label_map_draws_the_ego_road_then_the_lane_markings_and_skips_polylines():
    ego_road = [
        _polygon("EgoRoad_Road", [[0, 0], [9, 0], [9, 9], [0, 9]], holes=[[[3, 3], [6, 3], [6, 6], [3, 6]]]),
        {
            "geometry": {"type": "LineString", "coordinates": [[0, 0], [9, 9]]},
            "properties": {"class": "RoadEdge_Other"},
        },
    ]
    lane_markings = [
        _polygon("lm_solid", [[0, 0], [2, 0], [2, 2], [0, 2]]),
        {"geometry": {"type": "Polygon", "coordinates": [[[7, 7], [9, 7], [9, 9], [7, 9]]]}, "properties": {}},
    ]
    label_map = rasterize_zod_image_annotations(ego_road, lane_markings, 12, 10)
    assert label_map.shape == (10, 12) and label_map.dtype == np.uint8
    assert label_map[5, 8] == int(ZodCameraSegmentationLabel.EGO_ROAD)
    assert label_map[4, 4] == int(ZodCameraSegmentationLabel.UNLABELED)  # the hole of the polygon
    assert label_map[1, 1] == int(ZodCameraSegmentationLabel.LANE_MARKING_SOLID)  # drawn over the ego road
    assert label_map[8, 8] == int(ZodCameraSegmentationLabel.ROAD_PAINTING)  # a lane-marking object without class
    assert label_map[5, 11] == int(ZodCameraSegmentationLabel.UNLABELED)
    assert rasterize_zod_image_annotations(None, None, 12, 10) is None


def test_the_zod_camera_labels_map_to_default_labels():
    assert ZodCameraSegmentationLabel.EGO_ROAD.to_default() == DefaultCameraSegmentationLabel.ROAD
    assert ZodCameraSegmentationLabel.UNLABELED.to_default() == DefaultCameraSegmentationLabel.IGNORE
    assert all(isinstance(label.to_default(), DefaultCameraSegmentationLabel) for label in ZodCameraSegmentationLabel)


def _frame_rows(tmp_path: Path, with_image: bool, **parser_kwargs):
    annotations = {
        "ego_road": [_polygon("EgoRoad_Road", [[10, 30], [80, 30], [80, 53], [10, 53]])],
        "lane_markings": [_polygon("lm_dashed", [[40, 40], [44, 40], [44, 50], [40, 50]])],
        "road_condition": {"wetness": True, "snow_coverage": False},
        "traffic_signs": [
            {
                "geometry": {"type": "MultiPoint", "coordinates": [[5, 6], [9, 2], [7, 8]]},
                "properties": {"class": "Stop"},
            }
        ],
    }
    objects = [
        zod_object("uuid-1", "Vehicle", "Car", location=[0.0, 15.0, -0.9]),
        zod_object("uuid-2", "Pedestrian", "Pedestrian"),  # 2D box only
    ]
    info = write_frame(
        tmp_path, "000001", FULL_SCAN_INDICES, objects=objects, with_image=with_image, annotations=annotations
    )
    write_trainval(tmp_path, "full", [info], [], [])
    (log_parser,) = ZodParser(splits=["zod_train"], zod_data_root=tmp_path, **parser_kwargs).get_log_parsers()
    return list(log_parser.iter_modalities_sync())


def test_a_frame_with_its_image_has_the_camera_the_annotation_map_and_the_record_at_the_keyframe(tmp_path: Path):
    rows = _frame_rows(tmp_path, with_image=True)
    keyframe_us = T0_US + 10 * SCAN_PERIOD_US + KEYFRAME_OFFSET_US
    assert [len([m for m in row.modalities if isinstance(m, ParsedCamera)]) for row in rows] == [0, 0, 0, 0, 1]
    keyframe = rows[-1].modalities
    (camera,) = [m for m in keyframe if isinstance(m, ParsedCamera)]
    assert camera.timestamp.time_us == keyframe_us
    (label_map,) = [m for m in keyframe if isinstance(m, Camera)]
    assert label_map.metadata.modality_key == "camera_semantic.kbcam_f0"
    assert label_map.image.shape == (IMAGE_HEIGHT, IMAGE_WIDTH)
    assert label_map.image[35, 20] == int(ZodCameraSegmentationLabel.EGO_ROAD)
    assert label_map.image[45, 42] == int(ZodCameraSegmentationLabel.LANE_MARKING_DASHED)
    assert label_map.camera_to_global_se3.transformation_matrix == pytest.approx(
        camera.camera_to_global_se3.transformation_matrix
    )
    (record,) = [m for m in keyframe if isinstance(m, CustomModality)]
    assert record.metadata.modality_id == "zod_annotations" and record.timestamp.time_us == keyframe_us
    assert record.data["road_condition"] == {"wetness": True, "snow_coverage": False}
    assert [(o["uuid"], o["has_3d"]) for o in record.data["objects_2d"]] == [("uuid-1", True), ("uuid-2", False)]
    assert record.data["objects_2d"][0]["box_2d"] == [0.0, 0.0, 1.0, 1.0]
    assert record.data["traffic_signs"][0]["box_2d"] == [5.0, 2.0, 9.0, 8.0]
    assert record.data["metadata"]["country_code"] == "SE"
    assert record.data["ego_road"][0]["properties"]["class"] == "EgoRoad_Road"


def test_without_images_the_annotation_map_is_still_written(tmp_path: Path):
    """The full Frames download has no images, but the annotations of all 100k frames."""
    keyframe = _frame_rows(tmp_path, with_image=False)[-1].modalities
    assert not [m for m in keyframe if isinstance(m, ParsedCamera)]
    assert [m.metadata.modality_key for m in keyframe if isinstance(m, Camera)] == ["camera_semantic.kbcam_f0"]


def test_the_annotation_map_and_record_can_be_turned_off(tmp_path: Path):
    keyframe = _frame_rows(tmp_path, with_image=True, camera_annotation_maps=False, include_annotation_record=False)[
        -1
    ].modalities
    assert not [m for m in keyframe if isinstance(m, (Camera, CustomModality))]
