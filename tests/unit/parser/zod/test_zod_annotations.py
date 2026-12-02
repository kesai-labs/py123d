from pathlib import Path

import numpy as np
import pytest

from py123d.datatypes import (
    BoxDetections2D,
    Camera,
    CameraID,
    CustomModality,
    DefaultBoxDetectionLabel,
    ModalityType,
    Timestamp,
)
from py123d.datatypes.sensors.camera_segmentation_label import DefaultCameraSegmentationLabel
from py123d.parser.base_dataset_parser import ParsedCamera
from py123d.parser.camera_segmentation_registry import ZodCameraSegmentationLabel
from py123d.parser.registry import ZodBoxDetectionLabel
from py123d.parser.zod.utils.zod_annotations import (
    rasterize_zod_image_annotations,
    zod_box_detections_2d,
    zod_scene,
    zod_traffic_sign_label,
)
from py123d.parser.zod.zod_parser import ZodParser

from .zod_fixtures import (
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    KEYFRAME_OFFSET_US,
    SCAN_PERIOD_US,
    T0_US,
    write_entry,
    write_trainval,
    zod_object,
)


def _polygon(object_class, ring, holes=()):
    return {"geometry": {"type": "Polygon", "coordinates": [ring, *holes]}, "properties": {"class": object_class}}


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


def _sign(uuid, sign_class, points):
    return {
        "geometry": {"type": "MultiPoint", "coordinates": points},
        "properties": {"annotation_uuid": uuid, "class": sign_class},
    }


def test_the_objects_and_traffic_signs_of_the_keyframe_become_2d_boxes_of_its_image():
    """Every object (also without a 3D box) and every traffic sign, with the annotation uuid as track token."""
    objects = [
        zod_object("uuid-1", "Vehicle", "Car", location=[0.0, 15.0, -0.9]),
        zod_object("uuid-2", "Pedestrian", "Pedestrian"),  # 2D box only
        zod_object("uuid-3", "TrafficSign", None),
    ]
    objects[0]["geometry"]["coordinates"] = [[10.5, 20.0], [30.0, 20.0], [30.0, 45.25], [10.5, 45.25]]
    signs = [
        _sign("uuid-3", "Prohibitory_MaximumSpeedLimit30Begin", [[5, 6], [9, 2], [7, 8]]),
        _sign("uuid-4", "unclear", [[1, 1], [2, 2]]),
    ]

    boxes = zod_box_detections_2d(objects, signs, Timestamp.from_us(1_000))

    assert boxes.modality_key == "box_detections_2d.kbcam_f0"
    assert boxes.modality_type == ModalityType.BOX_DETECTIONS_2D
    assert boxes.metadata.camera_id is CameraID.KBCAM_F0
    assert boxes.metadata.box_detection_label_class is ZodBoxDetectionLabel
    assert boxes.metadata.origin_names == ("object_detection", "traffic_signs")
    assert boxes.timestamp.time_us == 1_000
    assert [box.track_token for box in boxes] == ["uuid-1", "uuid-2", "uuid-3", "uuid-3", "uuid-4"]
    assert [boxes.origin_name(box) for box in boxes] == ["object_detection"] * 3 + ["traffic_signs"] * 2
    assert boxes[0].box == (10.5, 20.0, 30.0, 45.25)  # x1, y1, x2, y2 in pixels of the image
    assert boxes[3].box == (5.0, 2.0, 9.0, 8.0)
    assert [box.label for box in boxes] == [
        ZodBoxDetectionLabel.VEHICLE_CAR,
        ZodBoxDetectionLabel.PEDESTRIAN,
        ZodBoxDetectionLabel.TRAFFIC_SIGN,
        ZodBoxDetectionLabel.TRAFFIC_SIGN_PROHIBITORY_MAXIMUM_SPEED_LIMIT_30_BEGIN,
        ZodBoxDetectionLabel.TRAFFIC_SIGN_UNCLEAR,
    ]
    assert boxes[3].default_label is DefaultBoxDetectionLabel.TRAFFIC_SIGN
    assert len(zod_box_detections_2d([], None, Timestamp.from_us(1_000))) == 0  # annotated, no boxes
    assert zod_box_detections_2d(None, None, Timestamp.from_us(1_000)) is None


def test_the_traffic_sign_classes_of_the_devkit_have_labels():
    """The labels have the value 40 + the class index of the devkit (zod/anno/tsr/class_map.py), 39 when unclear."""
    assert zod_traffic_sign_label("NotListed").value == 40
    assert zod_traffic_sign_label("Indication_CameraSurveillance").value == 41
    assert zod_traffic_sign_label("Mandatory_ProceedStraightOrTurnRight").value == 46
    assert zod_traffic_sign_label("Prohibitory_MaximumSpeedLimit10Begin").value == 63
    assert zod_traffic_sign_label("unclear") is ZodBoxDetectionLabel.TRAFFIC_SIGN_UNCLEAR
    assert zod_traffic_sign_label("A_SignOfTheFuture") is ZodBoxDetectionLabel.TRAFFIC_SIGN_NOT_LISTED
    sign_labels = [label for label in ZodBoxDetectionLabel if label.name.startswith("TRAFFIC_SIGN_")]
    assert len(sign_labels) == 157 and {label.value for label in sign_labels} == set(range(39, 196))


def test_the_scene_holds_the_tags_and_the_raw_polygons():
    ego_road = [
        {"geometry": {"type": "LineString", "coordinates": [[0, 0], [9, 9]]}, "properties": {"class": "RoadEdge_Other"}}
    ]
    lane_markings = [_polygon("lm_dashed", [[40, 40], [44, 40], [44, 50], [40, 50]])]
    lane_markings[0]["properties"]["InstanceID"] = 1
    metadata = {"country_code": "DE", "road_type": "city", "time_of_day": "day"}
    scene = zod_scene(
        metadata, {"wetness": True, "snow_coverage": False}, ego_road, lane_markings, Timestamp.from_us(7)
    )
    assert scene.modality_key == "custom.zod_scene" and scene.timestamp.time_us == 7
    assert scene.metadata.metadata["scene_tags"] == {**metadata, "wetness": True, "snow_coverage": False}
    assert scene.data == {"ego_road": ego_road, "lane_markings": lane_markings}
    # The metadata.json of the Drives holds its JSON as a string; Drives have no image annotations.
    drive = zod_scene('{"country_code": "SE"}', None, None, None, Timestamp.from_us(7))
    assert drive.metadata.metadata["scene_tags"] == {"country_code": "SE"}
    assert drive.data == {"ego_road": None, "lane_markings": None}
    assert zod_scene(None, None, None, None, Timestamp.from_us(7)) is None


def _keyframe_modalities(tmp_path: Path, with_image: bool):
    annotations = {
        "ego_road": [_polygon("EgoRoad_Road", [[10, 30], [80, 30], [80, 53], [10, 53]])],
        "lane_markings": [_polygon("lm_dashed", [[40, 40], [44, 40], [44, 50], [40, 50]])],
        "road_condition": {"wetness": True, "snow_coverage": False},
        "traffic_signs": [_sign("uuid-1", "Priority_Stop", [[5, 6], [9, 2], [7, 8]])],
    }
    objects = [
        zod_object("uuid-1", "Vehicle", "Car", location=[0.0, 15.0, -0.9]),
        zod_object("uuid-2", "Pedestrian", "Pedestrian"),  # 2D box only
    ]
    keyframe_us = T0_US + 10 * SCAN_PERIOD_US + KEYFRAME_OFFSET_US
    info = write_entry(
        tmp_path,
        "single_frames/000001",
        "000001",
        range(21),  # a frame: the keyframe scan (10) and the ten scans before and after it
        10,
        image_times_us=[keyframe_us] if with_image else [],
        objects=objects,
        annotations=annotations,
    )
    write_trainval(tmp_path, "frames", "full", [info], [], [])
    (log_parser,) = ZodParser(splits=["zod_train"], zod_data_root=tmp_path).get_log_parsers()
    rows = list(log_parser.iter_modalities_sync())
    other_rows = rows[:10] + rows[11:]
    assert not any(
        isinstance(m, (BoxDetections2D, Camera, CustomModality)) for row in other_rows for m in row.modalities
    )
    return rows[10].modalities, keyframe_us


def test_the_keyframe_row_has_the_2d_boxes_the_label_map_and_the_scene(tmp_path: Path):
    keyframe, keyframe_us = _keyframe_modalities(tmp_path, with_image=True)
    (camera,) = [m for m in keyframe if isinstance(m, ParsedCamera)]
    assert camera.timestamp.time_us == keyframe_us
    (boxes,) = [m for m in keyframe if isinstance(m, BoxDetections2D)]
    assert boxes.timestamp == camera.timestamp
    assert [(box.track_token, box.label) for box in boxes] == [
        ("uuid-1", ZodBoxDetectionLabel.VEHICLE_CAR),
        ("uuid-2", ZodBoxDetectionLabel.PEDESTRIAN),
        ("uuid-1", ZodBoxDetectionLabel.TRAFFIC_SIGN_PRIORITY_STOP),
    ]
    (label_map,) = [m for m in keyframe if isinstance(m, Camera)]
    assert label_map.metadata.modality_key == "camera_semantic.kbcam_f0" and label_map.timestamp == camera.timestamp
    assert label_map.image.shape == (IMAGE_HEIGHT, IMAGE_WIDTH)
    assert label_map.image[35, 20] == int(ZodCameraSegmentationLabel.EGO_ROAD)
    assert label_map.image[45, 42] == int(ZodCameraSegmentationLabel.LANE_MARKING_DASHED)
    assert label_map.camera_to_global_se3.transformation_matrix == pytest.approx(
        camera.camera_to_global_se3.transformation_matrix
    )
    (scene,) = [m for m in keyframe if isinstance(m, CustomModality)]
    assert scene.metadata.modality_id == "zod_scene" and scene.timestamp == camera.timestamp
    assert scene.metadata.metadata["scene_tags"] == {
        "country_code": "SE",
        "road_type": "city",
        "time_of_day": "day",
        "wetness": True,
        "snow_coverage": False,
    }
    assert scene.data["ego_road"][0]["properties"]["class"] == "EgoRoad_Road"
    assert scene.data["lane_markings"][0]["properties"]["class"] == "lm_dashed"


def test_without_images_the_annotations_are_still_written(tmp_path: Path):
    """The images are optional in the devkit's download; the annotations of the keyframe are written without them."""
    keyframe, _ = _keyframe_modalities(tmp_path, with_image=False)
    assert not [m for m in keyframe if isinstance(m, ParsedCamera)]
    keys = [m.metadata.modality_key for m in keyframe if isinstance(m, (BoxDetections2D, Camera, CustomModality))]
    assert keys == ["box_detections_2d.kbcam_f0", "camera_semantic.kbcam_f0", "custom.zod_scene"]
