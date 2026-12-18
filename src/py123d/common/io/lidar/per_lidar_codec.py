"""A codec per lidar: which codec each lidar of a log uses, and the blob that holds a sweep of lidars with different
codecs.

The log writer configuration names a default lidar codec (``lidar_codec``), optionally a codec for spinning lidars
(``lidar_codec_spinning``), optionally a codec for the other lidars (``lidar_codec_nonspinning``) and optionally a
codec for single lidars by name (``lidar_codecs``). :func:`lidar_codec_of` picks the codec of one lidar from these and
from :attr:`LidarMetadata.lidar_model`. The codec :data:`SMALLEST` codes the lidar with every candidate codec
(``lidar_codec`` and ``lidar_codec_spinning``) and keeps the smallest blob, sweep by sweep.

A lidar file whose points all go to one codec stores the plain blob of that codec. A merged lidar file (several lidars
in one sweep, told apart by the feature ``ids``) whose lidars use different codecs stores every sweep as one per-lidar
blob (:func:`encode_point_cloud_per_lidar`): the points of every codec are coded on their own with that codec (every
lidar of :data:`SMALLEST` on its own), and the blob records which rows went where. Decoding gives every row back at its
place: a part whose codec keeps the order of its points (LAZ, Draco, IPC, Spindle for most datasets) comes back in
the order of the input, a part of kedec or of Spindle that reorders in the order that codec gives. All features are
kept.

Layout: the magic ``PL3D``, a version byte, then a msgpack map with ``rows`` (the number of points), ``parts`` (per
part the codec name, the lidar ids and the blob of that codec), ``runs`` (the part of every row, run-length coded as
int32 pairs of part and length) and ``features`` (name, dtype and trailing shape of every feature).
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import msgpack
import numpy as np
import numpy.typing as npt

from py123d.common.io.lidar.point_cloud_codec_config import PointCloudCodecConfig
from py123d.datatypes.sensors.lidar import LidarFeature, LidarMetadata, LidarModel, LidarScanPattern

PER_LIDAR_MAGIC = b"PL3D"
PER_LIDAR_VERSION = 1
IDS_FEATURE = LidarFeature.IDS.serialize()
# The codec of a lidar that is coded with every candidate codec, keeping the smallest blob of every sweep.
SMALLEST = "smallest"
# The codec of the rows with a non-finite position in a per-lidar blob (lossless, keeps every row).
NONFINITE_CODEC = "ipc_zstd"

PointCloud = Tuple[npt.NDArray[np.float32], Optional[Dict[str, npt.NDArray]]]


def is_spinning(lidar_model: Optional[LidarModel]) -> bool:
    """Whether a lidar model says that the lidar spins.

    :param lidar_model: The lidar model, or None if the metadata has none.
    :return: True only for a lidar model with the scan pattern SPINNING.
    """
    return lidar_model is not None and lidar_model.scan_pattern == LidarScanPattern.SPINNING


def lidar_codec_of(
    lidar_metadata: LidarMetadata,
    lidar_codec: str,
    lidar_codec_spinning: Optional[str] = None,
    lidar_codecs: Optional[Mapping[str, str]] = None,
    lidar_codec_nonspinning: Optional[str] = None,
) -> str:
    """The codec of one lidar.

    In this order: the codec named for the lidar in ``lidar_codecs`` (by the name of its :class:`LidarID`, e.g.
    ``"LIDAR_TOP"``, or by its lidar name). A lidar whose lidar model says SPINNING uses ``lidar_codec_spinning``, or
    ``lidar_codec`` if that is None. Any other lidar (no lidar model, or another scan pattern) uses
    ``lidar_codec_nonspinning``, or ``lidar_codec`` if that is None.

    :param lidar_metadata: The metadata of the lidar.
    :param lidar_codec: The default codec.
    :param lidar_codec_spinning: The codec of spinning lidars, or None for the default codec.
    :param lidar_codecs: Codec by lidar, or None.
    :param lidar_codec_nonspinning: The codec of the other lidars (a codec or :data:`SMALLEST`), or None for the
        default codec.
    :return: The codec name, or :data:`SMALLEST`.
    """
    for key in (lidar_metadata.lidar_id.name, lidar_metadata.lidar_name):
        if lidar_codecs and key in lidar_codecs:
            return lidar_codecs[key]
    if is_spinning(lidar_metadata.lidar_model):
        return lidar_codec_spinning or lidar_codec
    if lidar_codec_nonspinning:
        return lidar_codec_nonspinning
    return lidar_codec


def encode_point_cloud_per_lidar(
    point_cloud_3d: npt.NDArray,
    point_cloud_features: Optional[Mapping[str, npt.NDArray]],
    codec_of_lidar: Mapping[int, str],
    default_codec: str,
    config: Optional[PointCloudCodecConfig] = None,
    sensor_poses: Optional[Mapping[int, Sequence[float]]] = None,
    lidar_models: Optional[Mapping[int, LidarModel]] = None,
    candidates: Sequence[str] = (),
) -> bytes:
    """Code a sweep of several lidars, every lidar with its own codec.

    If all points go to one codec (the sweep has one lidar, or no feature ``ids``, or the other lidars have no points),
    the blob is the plain blob of that codec. Otherwise it is a per-lidar blob (see the module docstring). A lidar of
    :data:`SMALLEST` is coded with every codec of ``candidates``, and the smallest blob is kept.

    :param point_cloud_3d: (N, 3) positions in the ego frame.
    :param point_cloud_features: The per-point features; ``ids`` tells the lidars apart.
    :param codec_of_lidar: Lidar id -> codec name or :data:`SMALLEST`.
    :param default_codec: The codec of points whose lidar is not in ``codec_of_lidar`` (and of a sweep without ``ids``
        whose lidars use different codecs).
    :param config: Codec settings.
    :param sensor_poses: Lidar id -> pose (x, y, z, qw, qx, qy, qz) in the ego frame; every codec gets the poses of its
        own lidars only.
    :param lidar_models: Lidar id -> :class:`LidarModel`; every codec gets the models of its own lidars only.
    :param candidates: The codecs that :data:`SMALLEST` chooses from.
    :return: The blob.
    """
    from py123d.common.io.lidar.point_cloud_codec_registry import encode_point_cloud

    features = map_arrays(point_cloud_features or {})
    ids = features.get(IDS_FEATURE)
    sensor_poses = sensor_poses or {}
    lidar_models = lidar_models or {}
    num_points = len(point_cloud_3d)
    if SMALLEST in codec_of_lidar.values() and not candidates:
        raise ValueError(f"The lidar codec {SMALLEST!r} needs candidate codecs.")

    def code(
        codec: str, lidars: Optional[Sequence[int]], xyz: npt.NDArray, values: Optional[Mapping]
    ) -> Tuple[str, bytes]:
        # One codec for the whole sweep gets every pose and model, as without a codec per lidar.
        poses = sensor_poses if lidars is None else {key: sensor_poses[key] for key in lidars if key in sensor_poses}
        models = lidar_models if lidars is None else {key: lidar_models[key] for key in lidars if key in lidar_models}
        if codec != SMALLEST:
            return codec, encode_point_cloud(codec, xyz, values, config=config, sensor_poses=poses, lidar_models=models)
        blobs = [
            (len(blob), index, name, blob)
            for index, name in enumerate(candidates)
            for blob in [encode_point_cloud(name, xyz, values, config=config, sensor_poses=poses, lidar_models=models)]
        ]
        _, _, name, blob = min(blobs)
        return name, blob

    if ids is None or np.asarray(ids).ndim != 1:
        # The lidars of the points are not known: one codec for all of them.
        used = set(codec_of_lidar.values())
        codec = used.pop() if len(used) == 1 else default_codec
        return code(codec, None, point_cloud_3d, point_cloud_features)[1]

    ids = np.asarray(ids)
    present = [int(value) for value in np.unique(ids)]
    # The parts: one per codec (in the order of their first lidar, by id), one per lidar of SMALLEST.
    units: List[Tuple[str, List[int]]] = []
    for lidar_id in present:
        codec = codec_of_lidar.get(lidar_id, default_codec)
        unit = next((unit for unit in units if unit[0] == codec and codec != SMALLEST), None)
        if unit is None:
            units.append((codec, [lidar_id]))
        else:
            unit[1].append(lidar_id)
    if len(units) <= 1:
        codec, lidars = units[0] if units else (default_codec, [])
        return code(codec, None if codec != SMALLEST else lidars, point_cloud_3d, point_cloud_features)[1]

    part_of_lidar = {lidar_id: index for index, (_, lidars) in enumerate(units) for lidar_id in lidars}
    lookup_ids = np.array(present, dtype=np.int64)
    lookup_parts = np.array([part_of_lidar[lidar_id] for lidar_id in present], dtype=np.int32)
    part_of_row = lookup_parts[np.searchsorted(lookup_ids, ids.astype(np.int64))]

    # Some codecs (kedec) drop points that are not finite, so such a part would not decode to its own rows. The rows
    # with a non-finite position go to an extra lossless part, except from parts of Spindle, which keeps them.
    finite = np.isfinite(np.asarray(point_cloud_3d, dtype=np.float64)).all(axis=1)
    if not finite.all():
        keeps_rows = np.array([codec == "spindle" for codec, _ in units])
        moved = ~finite & ~keeps_rows[part_of_row]
        if moved.any():
            units.append((NONFINITE_CODEC, sorted({int(value) for value in ids[moved]})))
            part_of_row[moved] = len(units) - 1

    parts: List[Dict[str, Any]] = []
    for index, (codec, lidars) in enumerate(units):
        rows = np.flatnonzero(part_of_row == index)
        values = {name: value[rows] for name, value in features.items()}
        name, blob = code(codec, lidars, np.asarray(point_cloud_3d)[rows], values)
        parts.append({"codec": name, "ids": lidars, "rows": int(len(rows)), "blob": blob})

    starts = np.flatnonzero(np.diff(part_of_row, prepend=-1)) if num_points else np.zeros(0, dtype=np.int64)
    lengths = np.diff(np.append(starts, num_points))
    runs = np.column_stack([part_of_row[starts], lengths]).astype(np.int32)
    head = {
        "rows": int(num_points),
        "parts": parts,
        "runs": runs.tobytes(),
        "features": [[name, value.dtype.str, list(value.shape[1:])] for name, value in features.items()],
    }
    return PER_LIDAR_MAGIC + bytes([PER_LIDAR_VERSION]) + msgpack.packb(head, use_bin_type=True)


def map_arrays(features: Mapping[str, npt.ArrayLike]) -> Dict[str, npt.NDArray]:
    """The features as numpy arrays.

    :param features: The features.
    :return: Feature name -> array.
    """
    return {name: np.asarray(values) for name, values in features.items()}


def is_per_lidar_binary(blob: bytes) -> bool:
    """Whether a blob is a per-lidar blob (from its magic bytes).

    :param blob: The blob.
    :return: True for a per-lidar blob.
    """
    return bytes(blob[:4]) == PER_LIDAR_MAGIC


def load_point_cloud_from_per_lidar_binary(blob: bytes) -> PointCloud:
    """Decode a per-lidar blob: every part with its own codec, every row at its place.

    :param blob: The blob.
    :return: (N, 3) float32 positions in the ego frame, and the features.
    """
    from py123d.common.io.lidar.point_cloud_codec_registry import decode_point_cloud

    if blob[4] != PER_LIDAR_VERSION:
        raise ValueError(f"Per-lidar blob of version {blob[4]}; this version of py123d reads {PER_LIDAR_VERSION}.")
    head = msgpack.unpackb(bytes(blob[5:]), raw=False)
    num_points = int(head["rows"])
    runs = np.frombuffer(head["runs"], dtype=np.int32).reshape(-1, 2)
    part_of_row = np.repeat(runs[:, 0], runs[:, 1])
    xyz = np.zeros((num_points, 3), dtype=np.float32)
    features: Dict[str, npt.NDArray] = {
        name: np.zeros([num_points] + list(tail), dtype=np.dtype(dtype)) for name, dtype, tail in head["features"]
    }
    for index, part in enumerate(head["parts"]):
        rows = np.flatnonzero(part_of_row == index)
        part_xyz, part_features = decode_point_cloud(part["blob"])
        if len(part_xyz) != len(rows):
            raise ValueError(
                f"Per-lidar blob: the {part['codec']} part of lidars {part['ids']} decodes to {len(part_xyz)} points, "
                f"expected {len(rows)}."
            )
        xyz[rows] = part_xyz
        for name, values in (part_features or {}).items():
            if name in features:
                features[name][rows] = values
    return xyz, features
