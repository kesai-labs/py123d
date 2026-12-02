"""The high-precision OxTS GNSS/IMU (``oxts.hdf5``) and the vehicle signals (``vehicle_data.hdf5``) of ZOD.

Read with h5py (``pip install py123d[zod]``). The field names follow the devkit: ``zod/data_classes/ego_motion.py``
(``EgoMotion.from_oxts_path``) and ``zod/data_classes/vehicle_data.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import numpy.typing as npt

from py123d.common.utils.dependencies import check_dependencies
from py123d.datatypes import CustomModality, CustomModalityMetadata, Timestamp
from py123d.datatypes.sensors.gnss import Gnss, GnssMetadata
from py123d.datatypes.sensors.imu import Imu, ImuMetadata
from py123d.geometry import PoseSE3, Vector3D
from py123d.parser.zod.utils.zod_constants import ZOD_VEHICLE_CONTROLS_MODALITY_ID, ZOD_VEHICLE_STATE_MODALITY_ID

# GPS epoch, devkit zod/data_classes/ego_motion.py OXTS_TIMESTAMP_OFFSET.
_OXTS_TIMESTAMP_OFFSET_S = datetime(1980, 1, 6, tzinfo=timezone.utc).timestamp()

# The OxTS body frame is x forward, y right, z down (its yaw rate has the opposite sign of the ego poses' yaw rate, its
# vertical specific force is -9.81 m/s^2 at rest): a rotation of 180 degrees about x from the reference frame.
_OXTS_TO_REFERENCE = PoseSE3(x=0.0, y=0.0, z=0.0, qw=0.0, qx=1.0, qy=0.0, qz=0.0)

OXTS_IMU_METADATA = ImuMetadata(imu_name="oxts_rt3000", imu_id="oxts", imu_to_imu_se3=_OXTS_TO_REFERENCE)


def _h5py():
    check_dependencies("h5py", optional_name="zod")
    import h5py

    return h5py


@dataclass
class ZodTimeSeries:
    """Samples of a group of signals at their own times (epoch microseconds)."""

    timestamps_us: npt.NDArray[np.int64]
    values: Dict[str, npt.NDArray]

    def __len__(self) -> int:
        return len(self.timestamps_us)

    def clipped(self, start_us: int, end_us: int) -> ZodTimeSeries:
        """The samples within [start_us, end_us], in time order, one per time stamp (the first of equal ones).

        The files of a sequence or drive cover more than its time span: the OxTS from 5 s before to 25 s after, the
        vehicle data about an hour around it.
        """
        order = np.argsort(self.timestamps_us, kind="stable")
        times = self.timestamps_us[order]
        keep = (times >= start_us) & (times <= end_us)
        keep[1:] &= np.diff(times) > 0
        indices = order[keep]
        return ZodTimeSeries(
            self.timestamps_us[indices], {name: values[indices] for name, values in self.values.items()}
        )


# The OxTS fields converted (the files have about 60, some of them groups).
_OXTS_FIELDS = (
    "angularRateX",
    "angularRateY",
    "angularRateZ",
    "accelerationX",
    "accelerationY",
    "accelerationZ",
    "posLat",
    "posLon",
    "posAlt",
    "stdDevPosNorth",
    "stdDevPosEast",
    "stdDevPosDown",
    "satellites",
    "velNorth",
    "velEast",
    "velDown",
)


def read_zod_oxts(path: Union[str, Path]) -> ZodTimeSeries:
    """Reads ``oxts.hdf5``: 100 Hz OxTS RT3000 samples. Times follow the devkit (GPS epoch + ``timestamp`` +
    ``leapSeconds``, ``EgoMotion.from_oxts_path``)."""
    h5py = _h5py()
    with h5py.File(path, "r") as file:
        timestamps_s = _OXTS_TIMESTAMP_OFFSET_S + file["timestamp"][()] + file["leapSeconds"][()]
        values = {key: np.asarray(file[key][()]) for key in _OXTS_FIELDS if key in file}
    timestamps_us = np.round(np.asarray(timestamps_s, dtype=np.float64) * 1e6).astype(np.int64)
    return ZodTimeSeries(timestamps_us, values)


def oxts_imu_samples(oxts: ZodTimeSeries) -> List[Imu]:
    """The OxTS gyroscope (deg/s in the file) and accelerometer (specific force, m/s^2) readings in the OxTS frame."""
    values = oxts.values
    angular = np.deg2rad(np.stack([values["angularRateX"], values["angularRateY"], values["angularRateZ"]], axis=-1))
    linear = np.stack([values["accelerationX"], values["accelerationY"], values["accelerationZ"]], axis=-1)
    return [
        Imu(
            timestamp=Timestamp.from_us(int(time_us)),
            metadata=OXTS_IMU_METADATA,
            angular_velocity=Vector3D(*angular[index]),
            linear_acceleration=Vector3D(*linear[index]),
        )
        for index, time_us in enumerate(oxts.timestamps_us)
    ]


def _optional(values: Dict[str, npt.NDArray], key: str, index: int, cast: Any = float) -> Optional[Any]:
    return cast(values[key][index]) if key in values else None


def oxts_gnss_samples(oxts: ZodTimeSeries, datum_lat_lon: Optional[Tuple[float, float]]) -> List[Gnss]:
    """The OxTS position fixes: WGS-84 latitude and longitude in degrees and ``posAlt`` in meters as the file gives it
    (ZOD does not state its reference; the file also has the geoid ``undulation``), with the standard deviations of
    the position (diagonal ENU covariance, NavSatFix type 2), the satellite count and the NED velocity."""
    values = oxts.values
    datum = None
    if datum_lat_lon is not None and len(oxts) > 0:
        datum = (float(datum_lat_lon[0]), float(datum_lat_lon[1]), float(values["posAlt"][0]))
    metadata = GnssMetadata(gnss_name="oxts_rt3000", gnss_id="oxts", datum_lla=datum, has_solution_quality=True)
    std_keys = ("stdDevPosEast", "stdDevPosNorth", "stdDevPosDown")
    has_std = all(key in values for key in std_keys)
    has_velocity = all(key in values for key in ("velNorth", "velEast", "velDown"))
    samples = []
    for index, time_us in enumerate(oxts.timestamps_us):
        covariance = None
        if has_std:
            covariance = np.diag([float(values[key][index]) ** 2 for key in std_keys]).reshape(9)
        samples.append(
            Gnss(
                timestamp=Timestamp.from_us(int(time_us)),
                metadata=metadata,
                latitude=float(values["posLat"][index]),
                longitude=float(values["posLon"][index]),
                altitude=float(values["posAlt"][index]),
                position_covariance=covariance,
                position_covariance_type=2 if has_std else None,
                num_satellites=_optional(values, "satellites", index, int),
                horizontal_accuracy=(
                    float(np.hypot(values["stdDevPosNorth"][index], values["stdDevPosEast"][index]))
                    if has_std
                    else None
                ),
                vertical_accuracy=_optional(values, "stdDevPosDown", index),
                velocity_ned=(
                    np.array([values["velNorth"][index], values["velEast"][index], values["velDown"][index]], float)
                    if has_velocity
                    else None
                ),
            )
        )
    return samples


# vehicle_data.hdf5 (devkit zod/data_classes/vehicle_data.py): group -> (signal name -> dataset path), all timestamps
# in nanoseconds.
_VEHICLE_STATE_SIGNALS = {
    "roll_rate_rad_s": "roll_rate_data/angle_rate/radians_per_second/value",
    "pitch_rate_rad_s": "pitch_rate_data/angle_rate/radians_per_second/value",
    "lateral_velocity_m_s": "lat_vel_data/velocity/meters_per_second/value",
    "longitudinal_velocity_m_s": "lon_vel_data/velocity/meters_per_second/value",
    "lateral_acceleration_m_s2": "lat_acc_data/acceleration/meters_per_second2/value",
    "longitudinal_acceleration_m_s2": "lon_acc_data/acceleration/meters_per_second2/value",
    "body_height_m": "body_height/body_height/meters/value",
    "body_pitch_rad": "body_pitch/angle/radians/value",
    # in the files of the Sequences and Drives, not in the devkit (each read where the file has it):
    "vertical_acceleration_m_s2": "vertical_acc_data/acceleration/meters_per_second2/value",
    "yaw_rate_rad_s": "yaw_rate_data/angle_rate/radians_per_second/value",
    "valid": "valid/unitless/value",
}
_VEHICLE_CONTROL_SIGNALS = {
    "acceleration_pedal_ratio": "acceleration_pedal/ratio/unitless/value",
    "brake_pedal_pressed": "brake_pedal_pressed/is_brake_pedal_pressed/unitless/value",
    "steering_wheel_angle_rad": "steering_wheel_angle/angle/radians/value",
    "steering_wheel_angle_rate_rad_s": "steering_wheel_angle/angle_rate/radians_per_second/value",
    "steering_wheel_torque_nm": "steer_wheel_torque/torque/newton_meters/value",
    "turn_indicator": "turn_indicator_status/state",
    "acceleration_pedal_pressed": "acceleration_pedal/is_pressed/unitless/value",
}
_SATELLITE_SIGNALS = {
    "altitude_m": "altitude/meters/value",
    "heading_deg": "heading/degrees/value",
    "latitude_nanodeg": "latposn/nanodegrees/value",
    "longitude_nanodeg": "longposn/nanodegrees/value",
    "num_satellites": "nrof_satellites/unitless/value",
    "speed_m_s": "speed/meters_per_second/value",
    "position_dop": "dilution_of_precision/position/unitless/value",
    "valid": "valid/unitless/value",
}


def _read_group(file: Any, group: str, signals: Dict[str, str]) -> Optional[ZodTimeSeries]:
    if group not in file:
        return None
    data = file[group]
    timestamps_us = (np.asarray(data["timestamp/nanoseconds/value"][()], dtype=np.int64) + 500) // 1000
    values = {name: np.asarray(data[path][()]) for name, path in signals.items() if path in data}
    return ZodTimeSeries(timestamps_us, values)


def read_zod_vehicle_data(path: Union[str, Path]) -> Dict[str, ZodTimeSeries]:
    """Reads ``vehicle_data.hdf5``: the groups ``ego_vehicle_data``, ``ego_vehicle_controls`` and ``satellite``."""
    h5py = _h5py()
    groups: Dict[str, ZodTimeSeries] = {}
    with h5py.File(path, "r") as file:
        for group, signals in (
            ("ego_vehicle_data", _VEHICLE_STATE_SIGNALS),
            ("ego_vehicle_controls", _VEHICLE_CONTROL_SIGNALS),
            ("satellite", _SATELLITE_SIGNALS),
        ):
            series = _read_group(file, group, signals)
            if series is not None:
                groups[group] = series
    return groups


def vehicle_signal_samples(series: ZodTimeSeries, modality_id: str) -> List[CustomModality]:
    """One custom modality row per sample of a group of vehicle signals (plain Python values)."""
    metadata = CustomModalityMetadata(modality_id=modality_id)
    names = list(series.values)
    return [
        CustomModality(
            data={name: series.values[name][index].item() for name in names},
            metadata=metadata,
            timestamp=Timestamp.from_us(int(time_us)),
        )
        for index, time_us in enumerate(series.timestamps_us)
    ]


def satellite_gnss_samples(series: ZodTimeSeries) -> List[Gnss]:
    """The consumer-grade satellite positioning of the vehicle, latitude and longitude in nanodegrees.

    The position changes about once a second. ``vehicle_data.hdf5`` logs it at 12.5 Hz: some files give every sample
    its own time stamp (a 12.5 Hz stream that repeats each fix until the next), others one time stamp per fix (kept
    once, about 1 Hz).
    """
    metadata = GnssMetadata(gnss_name="vehicle_satellite", gnss_id="satellite", has_solution_quality=True)
    values = series.values
    return [
        Gnss(
            timestamp=Timestamp.from_us(int(time_us)),
            metadata=metadata,
            latitude=float(values["latitude_nanodeg"][index]) * 1e-9,
            longitude=float(values["longitude_nanodeg"][index]) * 1e-9,
            altitude=float(values["altitude_m"][index]),
            num_satellites=_optional(values, "num_satellites", index, int),
            position_dop=_optional(values, "position_dop", index),
        )
        for index, time_us in enumerate(series.timestamps_us)
    ]


VEHICLE_GROUP_MODALITY_IDS = {
    "ego_vehicle_data": ZOD_VEHICLE_STATE_MODALITY_ID,
    "ego_vehicle_controls": ZOD_VEHICLE_CONTROLS_MODALITY_ID,
}
