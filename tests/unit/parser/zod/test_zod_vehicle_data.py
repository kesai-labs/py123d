"""The OxTS GNSS/IMU (oxts.hdf5) and the vehicle signals (vehicle_data.hdf5) of ZOD Sequences and Drives (h5py)."""

from collections import Counter
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("h5py")

from py123d.datatypes import CustomModality, Gnss, Imu  # noqa: E402
from py123d.datatypes.modalities.base_modality import ModalityType  # noqa: E402
from py123d.parser.zod.zod_parser import ZodParser  # noqa: E402

from .zod_fixtures import T0_US, convert_with_log_writer, write_sequence, write_trainval  # noqa: E402


def _log_parser(tmp_path: Path):
    write_trainval(tmp_path, "sequences", "mini", [write_sequence(tmp_path, "000005", with_vehicle_data=True)], [], [])
    (log_parser,) = ZodParser(splits=["zod-sequences-mini_train"], zod_data_root=tmp_path).get_log_parsers()
    return log_parser


def test_the_samples_within_the_log_are_converted_once_in_time_order(tmp_path: Path):
    by_key = {}
    for modality in _log_parser(tmp_path).iter_modalities_async():
        by_key.setdefault(modality.metadata.modality_key, []).append(modality.timestamp.time_us)
    for key, times in by_key.items():
        assert times == sorted(times), key
    # The samples within the ego poses (T0 to the last image at T0 + 0.968 s) and 0.1 s around them: 100 Hz OxTS,
    # 50 Hz signals, the one satellite fix in the span (once, its time stamp is repeated in the file).
    assert len(by_key["imu.oxts"]) == len(by_key["gnss.oxts"]) == 117
    assert by_key["imu.oxts"][0] == T0_US - 100_000 and by_key["imu.oxts"][-1] == T0_US + 1_060_000
    assert len(by_key["custom.zod_vehicle_controls"]) == len(by_key["custom.zod_vehicle_state"]) == 59
    assert by_key["gnss.satellite"] == [T0_US]


def test_sync_rows_take_the_nearest_sample_of_every_stream_within_50_ms(tmp_path: Path):
    rows = list(_log_parser(tmp_path).iter_modalities_sync())
    for row in rows:
        keys = Counter(modality.metadata.modality_key for modality in row.modalities)
        assert all(count == 1 for count in keys.values()), keys
        for modality in row.modalities:
            if isinstance(modality, (Imu, Gnss, CustomModality)):
                assert abs(modality.timestamp.time_us - row.timestamp.time_us) <= 50_000
    keys = Counter(m.metadata.modality_key for row in rows for m in row.modalities)
    assert keys["imu.oxts"] == keys["gnss.oxts"] == keys["custom.zod_vehicle_state"] == 9
    assert keys["gnss.satellite"] == 1  # the fix at T0 is 28.7 ms before the first row


def test_oxts_and_vehicle_data_values(tmp_path: Path):
    modalities = list(_log_parser(tmp_path).iter_modalities_async())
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


@pytest.mark.parametrize("async_conversion", [False, True])
def test_oxts_and_vehicle_data_roundtrip_through_the_log_writer(tmp_path: Path, async_conversion: bool):
    scene = convert_with_log_writer(
        tmp_path, write_sequence(tmp_path / "zod", "000005", with_vehicle_data=True), async_conversion
    )
    # All samples are stored in async mode (the scene's timestamp queries cover its iteration window only).
    assert scene._modality_table("imu.oxts").num_rows == (117 if async_conversion else 9)
    imu_times = scene.get_all_modality_timestamps(ModalityType.IMU, "oxts")
    imu = scene.get_modality_at_timestamp(imu_times[0], ModalityType.IMU, "oxts")
    assert imu.linear_acceleration.z == pytest.approx(-9.81)
    gnss_times = scene.get_all_modality_timestamps(ModalityType.GNSS, "satellite")
    assert scene.get_modality_at_timestamp(gnss_times[0], ModalityType.GNSS, "satellite").num_satellites == 9
