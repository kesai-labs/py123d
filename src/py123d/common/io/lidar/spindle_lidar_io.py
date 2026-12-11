"""The Spindle lidar codec (Holger Caesar, https://github.com/nightrome/spindle-lidar), an optional extra.

Spindle codes the sweep of a spinning lidar on its grid of firings and lasers, every point within a bound. The codec
and its adapter to 123D live in the package spindle-lidar (``pip install "py123d[spindle]"``, Python 3.10 or newer);
this module connects them to the point-cloud codec registry and imports spindle-lidar only when a Spindle blob is
encoded or decoded. The intensity keeps its ranks, not its values.

Spindle needs to know the lidar. There are two ways to tell it:

- By default, from the :class:`~py123d.datatypes.sensors.lidar.LidarModel` in the metadata of every lidar: the Spindle
  configuration of a spinning lidar is built from its laser elevations, so no dataset needs a configuration of its
  own. The points need the feature ``channel`` (the laser). Each lidar is coded on its own in its sensor frame; the
  decoded points come lidar by lidar (ascending id) in the order of Spindle's grid, so the order of the input is not
  kept (as with kedec). The points of a laser are expected in scan order, as the files of the datasets store them
  (with the feature ``timestamps`` they are sorted by time first); any other order only costs bytes. Points within :data:`NEAR_RADIUS_M` of the sensor, where the laser directions do not predict
  the points, are stored on a plain grid of the bound instead.
- ``PointCloudCodecConfig.spindle_config`` names a configuration that is shipped with spindle-lidar and was fitted to
  one dataset (see :data:`SPINDLE_CONFIGS`); the order of the input is then kept.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import msgpack
import numpy as np
import numpy.typing as npt

from py123d.common.io.lidar.kedec import zstd_parts
from py123d.common.io.lidar.point_cloud_codec_config import PointCloudCodecConfig
from py123d.datatypes.sensors.lidar import LidarModel, LidarScanPattern
from py123d.geometry.pose import PoseSE3

SPINDLE_MAGIC = b"SP3D"  # The blobs of the adapter of spindle-lidar (a configuration named in spindle_config).
SPINDLE_MODEL_MAGIC = b"SPLM"  # The blobs of this module (a configuration built from the LidarModel).
SPINDLE_MODEL_VERSION = 1

# Closer to the sensor, the lasers do not start at one point and the direction of a laser does not predict the point.
NEAR_RADIUS_M = 1.0
# Beyond this range (and for points that are not finite) a point is stored as it is.
FAR_RADIUS_M = 400.0
# A lidar with fewer points in a sweep has no grid to speak of: its points are stored as they are.
MIN_SPINDLE_POINTS = 64
# Spindle bounds the error in the sensor frame; the change to the ego frame in float32 adds less than this below 400 m.
FRAME_MARGIN_M = 1e-4

IDS_FEATURE = "ids"
INTENSITY_FEATURE = "intensity"
BEAM_FEATURE = "channel"
TIME_FEATURE = "timestamps"
_ZSTD_LEVEL = 19

# The Spindle configurations that the adapter of spindle-lidar 1.1 codes from what 123D stores, by dataset.
# Waymo ("waymo_top") is left out: its adapter re-reads the TFRecord file, which the registry does not pass.
SPINDLE_CONFIGS = {"nuscenes_hdl32e": "nuscenes", "kitti360_hdl64e": "kitti360", "av2_vlp32c": "av2-sensor"}


def _spindle():
    try:
        from spindle_lidar import py123d_codec
    except ImportError as error:
        raise ImportError(
            'The Spindle lidar codec needs the package spindle-lidar (Python 3.10 or newer): pip install "py123d[spindle]"'
        ) from error
    return py123d_codec


def is_spindle_binary(blob: bytes) -> bool:
    """Whether a blob was written by Spindle (from its magic bytes; needs no spindle-lidar)."""
    return bytes(blob[:4]) in (SPINDLE_MAGIC, SPINDLE_MODEL_MAGIC)


def encode_point_cloud_as_spindle_binary(
    point_cloud_3d: npt.NDArray,
    point_cloud_features: Optional[Mapping[str, npt.NDArray]] = None,
    config: Optional[PointCloudCodecConfig] = None,
    sensor_poses: Optional[Mapping[int, Sequence[float]]] = None,
    lidar_models: Optional[Mapping[int, LidarModel]] = None,
) -> bytes:
    """Code a sweep with Spindle.

    :param point_cloud_3d: (N, 3) positions in the ego frame, in the order of the file.
    :param point_cloud_features: The per-point features; ``channel`` (the laser) is needed.
    :param config: Codec settings (the ``spindle_*`` fields).
    :param sensor_poses: Lidar id -> pose (x, y, z, qw, qx, qy, qz) of the lidars in the ego frame.
    :param lidar_models: Lidar id -> :class:`LidarModel`, used unless ``spindle_config`` names a configuration.
    :return: The blob.
    """
    config = config if config is not None else PointCloudCodecConfig()
    if not config.spindle_config:
        return _encode_with_lidar_models(
            np.asarray(point_cloud_3d),
            {name: np.asarray(values) for name, values in (point_cloud_features or {}).items()},
            float(config.spindle_bound_m),
            sensor_poses or {},
            lidar_models or {},
        )
    if config.spindle_config not in SPINDLE_CONFIGS:
        raise ValueError(
            f"spindle_config must be empty (the LidarModel of the metadata is used) or one of "
            f"{sorted(SPINDLE_CONFIGS)}; got {config.spindle_config!r}."
        )
    spindle = _spindle()
    poses = {int(key): PoseSE3.from_list(pose).transformation_matrix for key, pose in (sensor_poses or {}).items()}
    settings = spindle.SpindleCodecConfig(spindle_tol=config.spindle_bound_m, spindle_config=config.spindle_config)
    return spindle.encode_sweep(
        np.asarray(point_cloud_3d),
        dict(point_cloud_features or {}),
        poses,
        SPINDLE_CONFIGS[config.spindle_config],
        settings,
    )


def load_point_cloud_from_spindle_binary(blob: bytes) -> Tuple[npt.NDArray[np.float32], Dict[str, npt.NDArray]]:
    """Decode a Spindle blob into (xyz, features)."""
    if bytes(blob[:4]) == SPINDLE_MODEL_MAGIC:
        return _decode_with_lidar_models(blob)
    spindle = _spindle()
    if blob[4] == spindle.VERSION_SWEEP:
        return spindle.load_sweep(blob)
    return spindle.load_point_cloud_from_spindle_binary(blob)


def spindle_lidar_version() -> str:
    """The installed version of spindle-lidar."""
    from importlib.metadata import version

    _spindle()
    return version("spindle-lidar")


# ------------------------------------------------------------------------------------------------------------------
# The configuration from the LidarModel
# ------------------------------------------------------------------------------------------------------------------


def _model_config(elevations: Sequence[int], histogram: npt.NDArray[np.int64], has_time: bool) -> Any:
    """The Spindle configuration of one spinning lidar.

    :param elevations: The elevation of every laser in 1e-5 rad, by laser index (:attr:`LidarModel.laser_elevations`).
    :param histogram: (256,) the intensity histogram that the intensity levels are taken from.
    :param has_time: Whether the time of every point is coded (microseconds, lossless).
    :return: The ``spindle_lidar.codec.LidarConfig``.
    """
    _spindle()
    from spindle_lidar import bright_intensity
    from spindle_lidar.codec import LidarConfig

    count = len(elevations)
    rows = np.argsort(np.asarray(elevations), kind="stable")  # The lasers from the lowest up.
    data = {
        "name": "lidar_model",
        "format_version": 1,
        # The firing of a point is found from its azimuth; the points are handed over firing by firing.
        "grid": {"source": "azimuth", "divisor": 1, "sort_azimuth": False},
        "order": {"mode": "key", "key": [row / count for row in range(count)]},
        "sensor_position": "origin",
        "lidars": 1,
        "intensity": {
            "levels": 8,
            "exact_from": bright_intensity.exact_threshold(histogram),
            "histogram": [int(value) for value in histogram],
        },
        "channels": ["x", "y", "z", "intensity", "laser"] + (["time"] if has_time else []),
        "lasers": {
            "count": count,
            "ring_of_row": rows.tolist(),
            "vertical_offset": [0.0] * count,
            "elevation_wave": None,
            # One table: the elevations of the model, no azimuth offsets. Spindle stores what a sweep differs by.
            "tables": [[int(elevations[row]) for row in rows] + [0] * count],
        },
        "extra": {"time": {"coder": "time", "unit": 1e-6, "bound": 0}} if has_time else {},
    }
    return LidarConfig(data)


def _histogram(coarse: npt.NDArray[np.uint8]) -> npt.NDArray[np.int64]:
    """The intensity histogram of a sweep from its stored form (256 values on a log scale)."""
    return np.maximum(np.round(2.0 ** (coarse.astype(np.float64) / 16.0) - 1.0), 0).astype(np.int64)


def _near_step(bound: float) -> float:
    """The step of the grid of the near points: every point within the bound."""
    return 2.0 * (bound - FRAME_MARGIN_M) / np.sqrt(3.0)


def _encode_with_lidar_models(
    points: npt.NDArray,
    features: Dict[str, npt.NDArray],
    bound: float,
    sensor_poses: Mapping[int, Sequence[float]],
    lidar_models: Mapping[int, LidarModel],
) -> bytes:
    """Code a sweep with a Spindle configuration per lidar that is built from its :class:`LidarModel`."""
    _spindle()
    from spindle_lidar import scan
    from spindle_lidar.codec import SpindleCodec

    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"Spindle: the point cloud must have shape (N, 3), got {points.shape}.")
    if bound < 10 * FRAME_MARGIN_M:
        raise ValueError(f"Spindle: spindle_bound_m must be at least {10 * FRAME_MARGIN_M} m, got {bound}.")
    for name, values in features.items():
        if values.ndim == 0 or values.shape[0] != len(points) or values.dtype.hasobject:
            raise ValueError(f"Spindle: feature {name!r} with shape {values.shape} and dtype {values.dtype}.")
    points = points.astype(np.float32)
    beams = features.get(BEAM_FEATURE)
    if beams is None or beams.ndim != 1 or beams.dtype.kind not in "iu":
        raise ValueError(f"Spindle needs the laser of every point in the feature {BEAM_FEATURE!r}.")
    ids = features.get(IDS_FEATURE)
    if ids is None:
        if len(lidar_models) != 1:
            raise ValueError(f"Spindle needs the feature {IDS_FEATURE!r} to tell the lidars of a sweep apart.")
        lidar_ids, lidar_of_point = list(lidar_models), None
    else:
        lidar_ids, lidar_of_point = np.unique(ids).tolist(), ids
    # What Spindle codes besides the points: the laser, and the intensity and the time if they have the usual type.
    intensity = features.get(INTENSITY_FEATURE)
    intensity = intensity if intensity is not None and intensity.dtype == np.uint8 and intensity.ndim == 1 else None
    times = features.get(TIME_FEATURE)
    times = times if times is not None and times.dtype == np.int64 and times.ndim == 1 else None
    coded = [BEAM_FEATURE] + [INTENSITY_FEATURE] * (intensity is not None) + [TIME_FEATURE] * (times is not None)

    lidars: List[Dict[str, Any]] = []
    order: List[npt.NDArray[np.int64]] = []  # The row of the input of every decoded row.
    in_spindle: List[npt.NDArray[np.bool_]] = []  # Whether a decoded row comes from the Spindle payload.
    for lidar_id in lidar_ids:
        model, pose = lidar_models.get(int(lidar_id)), sensor_poses.get(int(lidar_id))
        if model is None or model.scan_pattern != LidarScanPattern.SPINNING or model.laser_elevations is None:
            raise ValueError(
                f"Spindle codes spinning lidars with known laser elevations: the lidar with id {lidar_id} has no "
                f"such LidarModel in its metadata. Use another codec (kedec) or name a configuration in spindle_config."
            )
        if pose is None:
            raise ValueError(f"Spindle: no pose of the lidar with id {lidar_id}.")
        elevations = np.round(model.laser_elevations * 1e5).astype(np.int64)
        rows = np.arange(len(points)) if lidar_of_point is None else np.flatnonzero(lidar_of_point == lidar_id)
        laser = beams[rows].astype(np.int64)
        if len(laser) and (laser.min() < 0 or laser.max() >= len(elevations)):
            raise ValueError(
                f"Spindle: the lidar with id {lidar_id} ({model.model_name}) has {len(elevations)} lasers, "
                f"but its {BEAM_FEATURE!r} values go from {laser.min()} to {laser.max()}."
            )
        matrix = PoseSE3.from_list(list(pose)).transformation_matrix
        local = (points[rows].astype(np.float64) - matrix[:3, 3]) @ matrix[:3, :3]
        distance = np.linalg.norm(local, axis=1)
        spin = np.isfinite(distance) & (distance >= NEAR_RADIUS_M) & (distance < FAR_RADIUS_M)
        if spin.sum() < MIN_SPINDLE_POINTS:
            spin[:] = False
        near = np.isfinite(distance) & (distance < NEAR_RADIUS_M)
        entry: Dict[str, Any] = {"id": int(lidar_id), "pose": [float(value) for value in pose]}

        # 1. Spindle: the points on the grid of firings and lasers, sorted into the order of that grid.
        at = np.flatnonzero(spin)
        if len(at):
            if times is not None:
                at = at[np.argsort(times[rows[at]], kind="stable")]  # The grid needs every laser in scan order.
            value = intensity[rows[at]] if intensity is not None else np.zeros(len(at), dtype=np.uint8)
            coarse = np.minimum(np.round(16.0 * np.log2(1.0 + np.bincount(value, minlength=256))), 255).astype(np.uint8)
            config = _model_config(elevations.tolist(), _histogram(coarse), times is not None)
            setup = config.to_setup()
            row_of_laser = np.zeros(len(elevations), dtype=np.int64)
            row_of_laser[setup.ring_of_row] = np.arange(len(elevations))
            xyz = local[at].astype(np.float32)
            firing, _ = scan.build_grid(xyz.astype(np.float64), row_of_laser[laser[at]], None, 1, False)
            at = at[scan.canonical_order(firing, row_of_laser[laser[at]], setup.order_key)]
            xyz = local[at].astype(np.float32)
            value = intensity[rows[at]] if intensity is not None else value
            extra = {}
            if times is not None:
                entry["time_start"] = int(times[rows[at]].min())
                extra["time"] = times[rows[at]] - entry["time_start"]
            sweep = np.column_stack([xyz, value, laser[at]]).astype(np.float32)
            entry["payload"] = SpindleCodec(config, bound - FRAME_MARGIN_M).encode(sweep, None, extra)
            entry["elevations"] = elevations.tolist()
            entry["histogram"] = coarse.tobytes()
        parts = [at]

        # 2. The near points on a grid of the bound in the sensor frame, laser by laser, as differences.
        at = np.flatnonzero(near)
        at = at[np.argsort(laser[at], kind="stable")]
        if len(at):
            cells = np.round(local[at] / _near_step(bound)).astype(np.int64)
            entry["near"] = zstd_parts.compress(
                np.diff(cells, axis=0, prepend=0).astype(np.int16).tobytes(), _ZSTD_LEVEL
            )
        parts.append(at)

        # 3. The other points (not finite, very far, or a lidar with a handful of points) as they are.
        at = np.flatnonzero(~(spin | near))
        if len(at):
            entry["raw"] = zstd_parts.compress(points[rows[at]].tobytes(), _ZSTD_LEVEL)
        parts.append(at)

        entry["counts"] = [len(part) for part in parts]
        lidars.append(entry)
        order.append(rows[np.concatenate(parts)])
        in_spindle.append(np.arange(len(rows)) < len(parts[0]))

    rows = np.concatenate(order) if order else np.zeros(0, dtype=np.int64)
    rest = ~np.concatenate(in_spindle) if in_spindle else np.zeros(0, dtype=bool)
    stored = []
    for name, values in features.items():
        if name == IDS_FEATURE and ids is not None and ids.ndim == 1:
            stored.append([name, values.dtype.str, [], "id", b""])
            continue
        # A feature that Spindle codes is stored for the other points only; every other feature for all points.
        values = values[rows][rest] if name in coded else values[rows]
        data = zstd_parts.compress(np.ascontiguousarray(values).tobytes(), _ZSTD_LEVEL)
        stored.append([name, values.dtype.str, list(values.shape[1:]), "rest" if name in coded else "all", data])
    head = {"bound": bound, "lidars": lidars, "features": stored}
    return SPINDLE_MODEL_MAGIC + bytes([SPINDLE_MODEL_VERSION]) + msgpack.packb(head, use_bin_type=True)


def _decode_with_lidar_models(blob: bytes) -> Tuple[npt.NDArray[np.float32], Dict[str, npt.NDArray]]:
    """The inverse of :func:`_encode_with_lidar_models`."""
    if blob[4] != SPINDLE_MODEL_VERSION:
        raise ValueError(f"Spindle blob with a LidarModel: version {blob[4]} is not supported.")
    head = msgpack.unpackb(bytes(blob[5:]), raw=False)
    bound = head["bound"]
    xyz: List[npt.NDArray[np.float32]] = []
    in_spindle: List[npt.NDArray[np.bool_]] = []
    lidar_ids: List[npt.NDArray[np.int64]] = []
    coded: Dict[str, List[npt.NDArray]] = {BEAM_FEATURE: [], INTENSITY_FEATURE: [], TIME_FEATURE: []}
    for entry in head["lidars"]:
        num_spindle, num_near, num_raw = entry["counts"]
        matrix = PoseSE3.from_list(entry["pose"]).transformation_matrix
        if num_spindle:
            _spindle()
            from spindle_lidar.codec import SpindleCodec

            histogram = _histogram(np.frombuffer(entry["histogram"], dtype=np.uint8))
            codec = SpindleCodec(
                _model_config(entry["elevations"], histogram, "time_start" in entry), bound - FRAME_MARGIN_M
            )
            sweep = codec.decode(entry["payload"])
            xyz.append((sweep[:, :3].astype(np.float64) @ matrix[:3, :3].T + matrix[:3, 3]).astype(np.float32))
            coded[BEAM_FEATURE].append(sweep[:, 4])
            coded[INTENSITY_FEATURE].append(np.clip(np.round(sweep[:, 3]), 0, 255))
            if "time_start" in entry:
                coded[TIME_FEATURE].append(np.asarray(codec.last_extra["time"]).astype(np.int64) + entry["time_start"])
        if num_near:
            raw = zstd_parts.decompress(entry["near"], 6 * num_near)
            cells = np.cumsum(np.frombuffer(raw, dtype=np.int16).reshape(num_near, 3).astype(np.int64), axis=0)
            xyz.append(((cells * _near_step(bound)) @ matrix[:3, :3].T + matrix[:3, 3]).astype(np.float32))
        if num_raw:
            raw = zstd_parts.decompress(entry["raw"], 12 * num_raw)
            xyz.append(np.frombuffer(raw, dtype=np.float32).reshape(num_raw, 3))
        in_spindle.append(np.arange(num_spindle + num_near + num_raw) < num_spindle)
        lidar_ids.append(np.full(num_spindle + num_near + num_raw, entry["id"], dtype=np.int64))

    points = np.concatenate(xyz) if xyz else np.zeros((0, 3), dtype=np.float32)
    spindle = np.concatenate(in_spindle) if in_spindle else np.zeros(0, dtype=bool)
    features: Dict[str, npt.NDArray] = {}
    for name, dtype, tail, kind, data in head["features"]:
        dtype = np.dtype(dtype)
        if kind == "id":
            features[name] = np.concatenate(lidar_ids).astype(dtype) if lidar_ids else np.zeros(0, dtype=dtype)
            continue
        count = int((~spindle).sum()) if kind == "rest" else len(points)
        raw = zstd_parts.decompress(data, count * dtype.itemsize * int(np.prod(tail, dtype=np.int64)))
        values = np.frombuffer(raw, dtype=dtype).reshape([count] + list(tail))
        if kind == "rest":
            full = np.zeros(len(points), dtype=dtype)
            full[~spindle] = values
            if coded[name]:
                full[spindle] = np.concatenate(coded[name]).astype(dtype)
            values = full
        features[name] = values.copy() if kind == "all" else values
    return points, features
