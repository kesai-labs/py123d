from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from py123d.datatypes import BoxDetectionsSE3, Camera, CustomModality, EgoStateSE3, Gnss, Imu
from py123d.datatypes.sensors.lidar import LidarID
from py123d.datatypes.sensors.radar import RadarFeature, RadarID
from py123d.parser.base_dataset_parser import ParsedCamera, ParsedLidar, ParsedRadar
from py123d.parser.zod.utils.zod_utils import nearest_assignment
from py123d.parser.zod.zod_parser import ZodParser
from py123d.parser.zod.zod_sensor_io import load_zod_radar_point_cloud_data_from_path

from .zod_fixtures import (
    CAMERA_TO_EGO,
    KEYFRAME_OFFSET_US,
    RADAR_PERIOD_US,
    SCAN_PERIOD_US,
    T0_US,
    constant_velocity_pose,
    write_sequence,
    write_trainval,
    zod_object,
)


def _sequence_parser(tmp_path: Path, **kwargs) -> "ZodParser":
    info = write_sequence(
        tmp_path, "000005", objects=[zod_object("uuid-1", "Vehicle", "Car", location=[0.0, 15.0, -0.9])]
    )
    write_trainval(tmp_path, "mini", [info], [], [], subset="sequences")
    return ZodParser(splits=["zod-sequences_train"], zod_data_root=tmp_path, version="mini", **kwargs)


def _of_type(modalities, cls):
    return [modality for modality in modalities if isinstance(modality, cls)]


def test_the_splits_select_the_subset_and_its_trainval_file(tmp_path: Path):
    parser = _sequence_parser(tmp_path)
    (log_parser,) = parser.get_log_parsers()
    assert (log_parser.get_log_metadata().split, log_parser.get_log_metadata().log_name) == (
        "zod-sequences_train",
        "000005",
    )
    with pytest.raises(AssertionError):  # no trainval-frames-mini.json
        ZodParser(splits=["zod_train"], zod_data_root=tmp_path, version="mini")


def test_every_scan_of_a_sequence_is_a_sweep_and_the_boxes_are_at_the_keyframe(tmp_path: Path):
    (log_parser,) = _sequence_parser(tmp_path).get_log_parsers()
    rows = list(log_parser.iter_modalities_sync())

    assert [row.timestamp.time_us for row in rows] == [
        T0_US + k * SCAN_PERIOD_US + KEYFRAME_OFFSET_US for k in range(9)
    ]
    assert all(len(_of_type(row.modalities, ParsedLidar)) == 1 for row in rows)
    assert [len(_of_type(row.modalities, BoxDetectionsSE3)) for row in rows] == [0, 0, 0, 0, 1, 0, 0, 0, 0]
    (boxes,) = _of_type(rows[4].modalities, BoxDetectionsSE3)
    assert boxes.timestamp.time_us == T0_US + 4 * SCAN_PERIOD_US + KEYFRAME_OFFSET_US
    (box,) = list(boxes)
    assert box.bounding_box_se3.center_se3.x == pytest.approx(
        constant_velocity_pose(boxes.timestamp.time_us)[0, 3] + 16.06
    )


def test_sync_rows_take_the_nearest_sample_of_every_stream(tmp_path: Path):
    (log_parser,) = _sequence_parser(tmp_path).get_log_parsers()
    rows = list(log_parser.iter_modalities_sync())
    for row in rows:
        keys = Counter(modality.metadata.modality_key for modality in row.modalities)
        assert all(count == 1 for count in keys.values()), keys  # one sample per modality and row
        for modality in row.modalities:
            if not isinstance(modality, (ParsedLidar, BoxDetectionsSE3, Camera, CustomModality)):
                # every sample lies within half its stream's period of the row (the satellite at 1 Hz: 0.5 s)
                assert abs(modality.timestamp.time_us - row.timestamp.time_us) <= 500_000
    cameras = [m for row in rows for m in _of_type(row.modalities, ParsedCamera)]
    assert len(cameras) == 9 and len({camera.timestamp.time_us for camera in cameras}) == 9
    for camera in cameras:  # 10.1 Hz images, each within 50 ms of its row
        row_time = next(r.timestamp.time_us for r in rows if camera in r.modalities)
        assert abs(camera.timestamp.time_us - row_time) <= 50_000
    keys = Counter(m.metadata.modality_key for row in rows for m in row.modalities)
    assert keys["radar.radar_merged"] == 9 and keys["imu.oxts"] == 9
    assert keys["custom.zod_annotations"] == 1 and keys["camera_semantic.kbcam_f0"] == 0  # no ego road / lanes


def test_async_iteration_keeps_every_sample_in_time_order(tmp_path: Path):
    (log_parser,) = _sequence_parser(tmp_path).get_log_parsers()
    modalities = list(log_parser.iter_modalities_async())
    by_key = {}
    for modality in modalities:
        by_key.setdefault(modality.metadata.modality_key, []).append(modality.timestamp.time_us)
    for key, times in by_key.items():
        assert times == sorted(times), key
    assert len(by_key["lidar.lidar_merged"]) == 9 and len(by_key["ego_state_se3"]) == 9
    assert len(by_key["camera.kbcam_f0"]) == 10  # all images (10.1 Hz over 1 s)
    assert len(by_key["radar.radar_merged"]) == 16
    # The samples within the ego poses (scans 0 to 8, 0.889 s) and 0.1 s around them: 100 Hz OxTS, 50 Hz signals,
    # the one satellite fix in the span (once, its time stamp is repeated in the file).
    assert len(by_key["imu.oxts"]) == len(by_key["gnss.oxts"]) == 109
    assert by_key["imu.oxts"][0] == T0_US - 100_000 and by_key["imu.oxts"][-1] == T0_US + 980_000
    assert len(by_key["custom.zod_vehicle_controls"]) == len(by_key["custom.zod_vehicle_state"]) == 55
    assert by_key["gnss.satellite"] == [T0_US]


def test_the_camera_pose_is_the_ego_pose_at_the_image_time_with_the_extrinsic(tmp_path: Path):
    (log_parser,) = _sequence_parser(tmp_path).get_log_parsers()
    cameras = [m for m in log_parser.iter_modalities_async() if isinstance(m, ParsedCamera)]
    camera = cameras[3]
    expected = constant_velocity_pose(camera.timestamp.time_us) @ CAMERA_TO_EGO
    assert camera.camera_to_global_se3.transformation_matrix == pytest.approx(expected)
    assert camera.metadata.camera_name == "front_blur" and "camera_front_blur" in str(camera.relative_path)
    (dnat_parser,) = _sequence_parser(tmp_path / "dnat", camera_anonymization="dnat").get_log_parsers()
    dnat = [m for m in dnat_parser.iter_modalities_async() if isinstance(m, ParsedCamera)]
    assert "camera_front_dnat" in str(dnat[0].relative_path)
    (no_camera_parser,) = _sequence_parser(tmp_path / "none", camera_anonymization=None).get_log_parsers()
    assert not [m for m in no_camera_parser.iter_modalities_async() if isinstance(m, ParsedCamera)]


def test_radar_scans_are_converted_from_spherical_coordinates_into_the_reference_frame(tmp_path: Path):
    (log_parser,) = _sequence_parser(tmp_path).get_log_parsers()
    radars = [m for m in log_parser.iter_modalities_async() if isinstance(m, ParsedRadar)]
    assert [r.timestamp.time_us for r in radars] == [T0_US + k * RADAR_PERIOD_US for k in range(16)]
    radar = radars[2]
    xyz, features = load_zod_radar_point_cloud_data_from_path(
        tmp_path / radar._relative_path, tmp_path, radar.load_kwargs
    )
    # 10 m straight ahead and 20 m to the left of the radar, which is 3.7 m ahead of the rear axle and 0.5 m up.
    assert xyz == pytest.approx(np.array([[13.7, 0.0, 0.5], [3.7, 20.0, 0.5]]), abs=1e-5)
    assert features[RadarFeature.TIMESTAMPS.serialize()].tolist() == [T0_US + 2 * RADAR_PERIOD_US] * 2
    assert features[RadarFeature.RADIAL_VELOCITY.serialize()].tolist() == [-1.5, 0.5]
    assert features[RadarFeature.IDS.serialize()].tolist() == [int(RadarID.RADAR_FRONT)] * 2
    assert set(radar.metadata.keys()) == {RadarID.RADAR_FRONT}


def test_oxts_and_vehicle_data(tmp_path: Path):
    (log_parser,) = _sequence_parser(tmp_path).get_log_parsers()
    modalities = list(log_parser.iter_modalities_async())
    imu = next(m for m in modalities if isinstance(m, Imu))
    assert imu.timestamp.time_us == T0_US - 100_000
    assert imu.angular_velocity.array == pytest.approx([0.0, 0.0, np.deg2rad(-10.0)])  # in the OxTS frame (z down)
    assert imu.linear_acceleration.array == pytest.approx([0.5, 0.0, -9.81])
    # The OxTS frame is the reference frame rotated by 180 degrees about x.
    assert imu.metadata.imu_to_imu_se3.rotation_matrix == pytest.approx(np.diag([1.0, -1.0, -1.0]))
    oxts_fix = next(m for m in modalities if isinstance(m, Gnss) and m.metadata.gnss_id == "oxts")
    assert (oxts_fix.latitude, oxts_fix.longitude, oxts_fix.altitude) == pytest.approx((57.7, 11.9, 30.0))
    assert oxts_fix.horizontal_accuracy == pytest.approx(0.05) and oxts_fix.vertical_accuracy == pytest.approx(0.05)
    assert oxts_fix.position_covariance == pytest.approx(np.diag([0.04**2, 0.03**2, 0.05**2]).reshape(9))
    assert oxts_fix.velocity_ned == pytest.approx([6.0, 8.0, 0.1]) and oxts_fix.num_satellites == 17
    assert oxts_fix.metadata.datum_lla == pytest.approx((57.7, 11.9, 30.0))
    satellite = next(m for m in modalities if isinstance(m, Gnss) and m.metadata.gnss_id == "satellite")
    assert (satellite.latitude, satellite.longitude, satellite.num_satellites) == pytest.approx((57.7, 11.9, 9))
    controls = next(
        m for m in modalities if isinstance(m, CustomModality) and m.metadata.modality_id == "zod_vehicle_controls"
    )
    assert controls.data == {"acceleration_pedal_ratio": 12.0, "steering_wheel_angle_rad": 0.1, "turn_indicator": 1}
    assert controls.timestamp.time_us == T0_US - 100_000


def test_options_turn_off_the_radar_and_the_vehicle_data(tmp_path: Path):
    (log_parser,) = _sequence_parser(tmp_path, include_radar=False, include_vehicle_data=False).get_log_parsers()
    keys = {m.metadata.modality_key for m in log_parser.iter_modalities_async()}
    assert keys == {
        "ego_state_se3",
        "lidar.lidar_merged",
        "camera.kbcam_f0",
        "box_detections_se3",
        "custom.zod_annotations",
    }


def test_nearest_assignment_uses_each_sample_once():
    rows = np.array([0, 100, 200, 300])
    assert nearest_assignment(rows, np.array([10, 95, 105, 290, 500]), 50) == {0: 0, 1: 1, 3: 3}
    assert nearest_assignment(rows, np.array([]), 50) == {}
    assert nearest_assignment(rows, np.array([150]), 50) == {1: 0}  # tie: the earlier row


def test_ego_states_are_at_the_sweep_times(tmp_path: Path):
    (log_parser,) = _sequence_parser(tmp_path).get_log_parsers()
    egos = [m for m in log_parser.iter_modalities_async() if isinstance(m, EgoStateSE3)]
    lidars = [m for m in log_parser.iter_modalities_async() if isinstance(m, ParsedLidar)]
    assert [e.timestamp.time_us for e in egos] == [lidar.load_kwargs["target_timestamp_us"] for lidar in lidars]
    assert set(lidars[0].metadata.keys()) == {LidarID.LIDAR_TOP, LidarID.LIDAR_SIDE_RIGHT, LidarID.LIDAR_SIDE_LEFT}
