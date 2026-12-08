"""A synthetic ZOD sequence written with the Arrow log writer (kedec lidar, JPEG camera, PNG label map, 2D boxes,
zod_scene) and read back through the scene API, in sync and async mode."""

from pathlib import Path

import pytest

from py123d.datatypes import CameraID, KannalaBrandtCameraMetadata, LidarID, ModalityType
from py123d.parser.camera_segmentation_registry import ZodCameraSegmentationLabel
from py123d.parser.registry import ZodBoxDetectionLabel

from .zod_fixtures import IMAGE_HEIGHT, IMAGE_WIDTH, convert_with_log_writer, write_sequence, zod_object


@pytest.mark.parametrize("async_conversion", [False, True])
def test_a_sequence_roundtrips_through_the_log_writer(tmp_path: Path, async_conversion: bool):
    objects = [zod_object("uuid-1", "Vehicle", "Car", location=[0, 15, -0.9])]
    ego_road = {"geometry": {"type": "Polygon", "coordinates": [[[10, 30], [80, 30], [80, 53], [10, 53]]]}}
    ego_road["properties"] = {"class": "EgoRoad_Road"}
    info = write_sequence(tmp_path / "zod", "000005", objects, annotations={"ego_road": [ego_road]})
    scene = convert_with_log_writer(tmp_path, info, async_conversion)

    assert scene.number_of_iterations == 9
    camera_metadata = scene.get_camera_metadatas()[CameraID.KBCAM_F0]
    assert isinstance(camera_metadata, KannalaBrandtCameraMetadata)
    assert camera_metadata.distortion.k2 == pytest.approx(-0.05365762817412967)
    assert scene.get_camera_at_iteration(4, CameraID.KBCAM_F0).image.shape == (IMAGE_HEIGHT, IMAGE_WIDTH, 3)
    assert scene._modality_table("camera.kbcam_f0").num_rows == (10 if async_conversion else 9)
    assert len(scene.get_lidar_at_iteration(4, LidarID.LIDAR_MERGED).xyz) == 3
    assert [box.attributes.track_token for box in scene.get_box_detections_se3_at_iteration(4)] == ["uuid-1"]
    label_map = scene.get_camera_semantic_at_iteration(4, CameraID.KBCAM_F0)
    assert label_map.metadata.segmentation_label_class is ZodCameraSegmentationLabel
    assert label_map.image[35, 20] == int(ZodCameraSegmentationLabel.EGO_ROAD)
    boxes_2d = scene.get_modality_at_iteration(4, ModalityType.BOX_DETECTIONS_2D, CameraID.KBCAM_F0)
    assert [(box.track_token, box.label) for box in boxes_2d] == [("uuid-1", ZodBoxDetectionLabel.VEHICLE_CAR)]
    assert boxes_2d.timestamp == scene.get_camera_at_iteration(4, CameraID.KBCAM_F0).timestamp
    zod_scene = scene.get_custom_modality_at_iteration(4, "zod_scene")
    assert zod_scene.metadata.metadata["scene_tags"]["country_code"] == "SE"
    assert zod_scene.data["ego_road"][0]["properties"]["class"] == "EgoRoad_Road"
    ego_state = scene.get_ego_state_se3_at_iteration(4)
    assert ego_state.dynamic_state_se3.velocity_3d.x == pytest.approx(10.0)  # inferred by the writer
