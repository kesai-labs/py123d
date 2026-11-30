from pathlib import Path

import numpy as np
import pytest

from py123d.datatypes.sensors.radar import RadarFeature, RadarID
from py123d.parser.base_dataset_parser import ParsedRadar
from py123d.parser.zod.utils.zod_utils import ZodEgoMotion, zod_radar_metadata
from py123d.parser.zod.zod_parser import ZodParser
from py123d.parser.zod.zod_sensor_io import load_zod_radar_point_cloud_data_from_path

from .zod_fixtures import (
    CALIBRATION,
    RADAR_WORLD_POINTS,
    constant_velocity_pose,
    convert_with_log_writer,
    radar_scan_times_us,
    write_sequence,
    write_trainval,
)


def _log_parser(tmp_path: Path):
    write_trainval(tmp_path, "sequences", "mini", [write_sequence(tmp_path, "000005", with_radar=True)], [], [])
    (log_parser,) = ZodParser(splits=["zod-sequences-mini_train"], zod_data_root=tmp_path).get_log_parsers()
    return log_parser


def _scan_times_within_the_ego_poses(tmp_path: Path) -> np.ndarray:
    """The radar file covers 1 s more on either side; the scans within the ego poses and 0.1 s around them count."""
    ego_times_us = ZodEgoMotion.from_json(tmp_path / "sequences/000005/ego_motion.json").timestamps_us
    times_us = radar_scan_times_us()
    return times_us[(times_us >= ego_times_us[0] - 100_000) & (times_us <= ego_times_us[-1] + 100_000)]


def test_the_radar_scans_within_the_ego_poses_are_a_stream_at_their_own_times(tmp_path: Path):
    radars = [m for m in _log_parser(tmp_path).iter_modalities_async() if isinstance(m, ParsedRadar)]
    assert [radar.timestamp.time_us for radar in radars] == _scan_times_within_the_ego_poses(tmp_path).tolist()
    scan_indices = [radar.load_kwargs["scan_index"] for radar in radars]
    assert scan_indices == list(range(scan_indices[0], scan_indices[0] + len(radars)))
    assert radars[0].metadata[RadarID.RADAR_FRONT].radar_to_imu_se3.x == pytest.approx(3.852)


def test_sync_rows_take_the_nearest_radar_scan_within_50_ms(tmp_path: Path):
    for row in _log_parser(tmp_path).iter_modalities_sync():
        (radar,) = [m for m in row.modalities if isinstance(m, ParsedRadar)]  # 60 ms scans: one within 30 ms
        assert abs(radar.timestamp.time_us - row.timestamp.time_us) <= 30_000


def test_a_radar_scan_is_loaded_in_the_reference_frame_with_its_features(tmp_path: Path):
    radar = next(m for m in _log_parser(tmp_path).iter_modalities_async() if isinstance(m, ParsedRadar))
    metadata = dict(radar.metadata)
    xyz, features = load_zod_radar_point_cloud_data_from_path(
        tmp_path / radar._relative_path, metadata, radar.load_kwargs
    )
    # The static world points where they are in the reference frame at the scan time.
    world_to_ego = np.linalg.inv(constant_velocity_pose(radar.timestamp.time_us))
    expected = RADAR_WORLD_POINTS @ world_to_ego[:3, :3].T + world_to_ego[:3, 3]
    assert xyz == pytest.approx(expected, abs=1e-4)
    assert features[RadarFeature.IDS.serialize()].tolist() == [int(RadarID.RADAR_FRONT)] * 2
    assert features[RadarFeature.TIMESTAMPS.serialize()].tolist() == [radar.timestamp.time_us] * 2
    # Approaching static points at 10 m/s: negative range rates.
    rel = expected - np.array([3.852, -0.006, 0.0])
    radial = -10.0 * rel[:, 0] / np.linalg.norm(rel, axis=1)
    assert features[RadarFeature.RADIAL_VELOCITY.serialize()] == pytest.approx(radial, abs=1e-4)
    assert features[RadarFeature.SNR.serialize()].tolist() == [20.0, 21.0]
    assert features[RadarFeature.CONFIDENCE.serialize()].tolist() == [2.0, 1.0]


def test_without_radar_extrinsics_there_is_no_radar_metadata():
    calibration = {"FC": {key: value for key, value in CALIBRATION["FC"].items() if key != "radar_extrinsics"}}
    assert zod_radar_metadata(calibration) is None
    assert zod_radar_metadata(CALIBRATION).radar_id is RadarID.RADAR_FRONT


@pytest.mark.parametrize("async_conversion", [False, True])
def test_the_radar_roundtrips_through_the_log_writer(tmp_path: Path, async_conversion: bool):
    info = write_sequence(tmp_path / "zod", "000005", with_radar=True)
    scene = convert_with_log_writer(tmp_path, info, async_conversion)
    radar = scene.get_radar_at_iteration(4, RadarID.RADAR_FRONT)
    assert radar is not None and len(radar.xyz) == 2
    offset_us = radar.timestamp.time_us - scene.get_timestamp_at_iteration(4).time_us
    # Sync: the scan of the row, nearest to the sweep time; async: the next scan (forward) after the sweep start.
    assert (0 <= offset_us < 60_000) if async_conversion else (abs(offset_us) <= 30_000)
    num_scans = len(_scan_times_within_the_ego_poses(tmp_path / "zod")) if async_conversion else 9
    assert scene._modality_table("radar.radar_merged").num_rows == num_scans
