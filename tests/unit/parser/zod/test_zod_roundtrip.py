"""A synthetic ZOD sequence written with the Arrow log writer (kedec lidar and radar, JPEG camera, PNG label map) and
read back through the scene API, in sync and async mode."""

from pathlib import Path

import numpy as np
import pytest

from py123d.api.scene.arrow.arrow_log_writer import ArrowLogWriter, SyncConfig
from py123d.api.scene.arrow.arrow_scene_api import ArrowSceneAPI
from py123d.api.scene.arrow.utils.log_writer_config import LogWriterConfig
from py123d.datatypes import CameraID, KannalaBrandtCameraMetadata, LidarID
from py123d.datatypes.modalities.base_modality import ModalityType
from py123d.datatypes.sensors.radar import RadarID
from py123d.parser.camera_segmentation_registry import ZodCameraSegmentationLabel
from py123d.parser.zod.zod_parser import ZodParser

from .zod_fixtures import IMAGE_HEIGHT, IMAGE_WIDTH, write_sequence, write_trainval, zod_object


def _polygon(object_class, ring):
    return {"geometry": {"type": "Polygon", "coordinates": [ring]}, "properties": {"class": object_class}}


def _convert(tmp_path: Path, async_conversion: bool) -> ArrowSceneAPI:
    data_root = tmp_path / "zod"
    info = write_sequence(
        data_root,
        "000005",
        objects=[zod_object("uuid-1", "Vehicle", "Car", location=[0.0, 15.0, -0.9])],
        annotations={"ego_road": [_polygon("EgoRoad_Road", [[10, 30], [80, 30], [80, 53], [10, 53]])]},
    )
    write_trainval(data_root, "mini", [info], [], [], subset="sequences")
    (log_parser,) = ZodParser(splits=["zod-sequences_train"], zod_data_root=data_root, version="mini").get_log_parsers()

    config = LogWriterConfig(
        async_conversion=async_conversion,
        camera_store_option="jpeg_binary",
        lidar_store_option="binary",
        lidar_codec="kedec",
        radar_store_option="binary",
        radar_codec="kedec",
    )
    writer = ArrowLogWriter(
        config,
        logs_root=tmp_path / "logs",
        sensors_root=tmp_path / "sensors",
        sync_config=SyncConfig(reference_column="lidar.lidar_merged.timestamp_us"),
    )
    log_metadata = log_parser.get_log_metadata()
    assert writer.reset(log_metadata)
    if async_conversion:
        for modality in log_parser.iter_modalities_async():
            writer.write_async(modality)
    else:
        for modalities_sync in log_parser.iter_modalities_sync():
            writer.write_sync(modalities_sync)
    writer.close()
    return ArrowSceneAPI(tmp_path / "logs" / log_metadata.split / log_metadata.log_name)


@pytest.mark.parametrize("async_conversion", [False, True])
def test_a_sequence_roundtrips_through_the_log_writer(tmp_path: Path, async_conversion: bool):
    scene = _convert(tmp_path, async_conversion)
    assert scene.number_of_iterations == 9

    camera_metadata = scene.get_camera_metadatas()[CameraID.KBCAM_F0]
    assert isinstance(camera_metadata, KannalaBrandtCameraMetadata)
    assert camera_metadata.distortion.k2 == pytest.approx(-0.05365762817412967)
    camera = scene.get_camera_at_iteration(4, CameraID.KBCAM_F0)
    assert camera is not None and camera.image.shape == (IMAGE_HEIGHT, IMAGE_WIDTH, 3)

    lidar = scene.get_lidar_at_iteration(4, LidarID.LIDAR_MERGED)
    assert len(lidar.xyz) == 3
    boxes = scene.get_box_detections_se3_at_iteration(4)
    assert [box.attributes.track_token for box in boxes] == ["uuid-1"]

    label_map = scene.get_camera_semantic_at_iteration(4, CameraID.KBCAM_F0)
    assert label_map.metadata.segmentation_label_class is ZodCameraSegmentationLabel
    assert label_map.image[35, 20] == int(ZodCameraSegmentationLabel.EGO_ROAD)

    # All samples are stored in async mode (the scene's timestamp queries cover its iteration window only).
    assert scene._modality_table("radar.radar_merged").num_rows == (16 if async_conversion else 9)
    assert scene._modality_table("imu.oxts").num_rows == (109 if async_conversion else 9)
    assert scene._modality_table("camera.kbcam_f0").num_rows == (10 if async_conversion else 9)
    radar_timestamps = scene.get_all_modality_timestamps(ModalityType.RADAR, RadarID.RADAR_MERGED)
    radar = scene.get_modality_at_timestamp(radar_timestamps[2], ModalityType.RADAR, RadarID.RADAR_MERGED)
    assert np.sort(radar.point_cloud_3d[:, 0]) == pytest.approx([3.7, 13.7], abs=0.03)

    record = scene.get_custom_modality_at_iteration(4, "zod_annotations")
    assert record["objects_2d"][0]["uuid"] == "uuid-1" and record["metadata"]["country_code"] == "SE"
    imu = scene.get_modality_at_timestamp(
        scene.get_all_modality_timestamps(ModalityType.IMU, "oxts")[0], ModalityType.IMU, "oxts"
    )
    assert imu.linear_acceleration.z == pytest.approx(-9.81)
    gnss = scene.get_modality_at_timestamp(
        scene.get_all_modality_timestamps(ModalityType.GNSS, "satellite")[0], ModalityType.GNSS, "satellite"
    )
    assert gnss.num_satellites == 9
