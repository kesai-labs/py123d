"""The Spindle lidar codec (Holger Caesar, https://github.com/nightrome/spindle-lidar), an optional extra.

Spindle codes the sweep of a spinning lidar on its grid of firings and lasers, every point within a bound (2 cm by
default). The codec and its adapter to 123D live in the package spindle-lidar (``pip install "py123d[spindle]"``,
Python 3.10 or newer). This module only connects the adapter (``spindle_lidar.py123d_codec``) to the point-cloud codec
registry: it tests the magic bytes of a blob without the package, and imports the package on the first sweep that is
encoded or decoded.

The adapter decides how to code every lidar of a sweep: with the Spindle configuration that is shipped for the dataset
and lidar (``spindle_dataset``, the dataset of the log), else with one fitted on the first sweep of that lidar (and
carried in the blob), else on a plain grid of the bound where Spindle does not pay off. The decoded points are within
the bound, in the order of the input, every feature is kept, and the intensity keeps its ranks.

Spindle is for spinning lidars. The lidar writer sends it only the lidars that should use it (see
:mod:`py123d.common.io.lidar.per_lidar_codec`); a lidar whose :class:`~py123d.datatypes.sensors.lidar.LidarModel` says
it does not spin is refused with an error that names it. The lidar model is metadata only: the adapter does not need it.
"""

from __future__ import annotations

from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import numpy.typing as npt

from py123d.common.io.lidar.point_cloud_codec_config import PointCloudCodecConfig
from py123d.datatypes.sensors.lidar import LidarFeature, LidarID, LidarModel, LidarScanPattern

# The magic bytes of the blobs of the adapter of spindle-lidar (b"SPDL": blobs written before spindle-lidar 1.0.0).
SPINDLE_MAGICS = (b"SP3D", b"SPDL")
# Blobs of an unreleased first version of this module, which built the configuration from the LidarModel.
UNSUPPORTED_MAGIC = b"SPLM"
IDS_FEATURE = LidarFeature.IDS.serialize()


def _spindle():
    """The 123D adapter of the package spindle-lidar."""
    try:
        from spindle_lidar import py123d_codec  # pyright: ignore[reportMissingImports]
    except ImportError as error:
        raise ImportError(
            'The Spindle lidar codec needs the package spindle-lidar (Python 3.10 or newer): pip install "py123d[spindle]"'
        ) from error
    if not hasattr(py123d_codec, "encode_point_cloud"):
        raise ImportError('The Spindle lidar codec needs spindle-lidar 1.1.1 or newer: pip install -U "py123d[spindle]"')
    return py123d_codec


def is_spindle_binary(blob: bytes) -> bool:
    """Whether a blob was written by Spindle (from its magic bytes; needs no spindle-lidar).

    :param blob: The blob.
    :return: True for a blob of Spindle.
    """
    return bytes(blob[:4]) in SPINDLE_MAGICS + (UNSUPPORTED_MAGIC,)


def check_spinning(
    point_cloud_features: Optional[Mapping[str, npt.NDArray]],
    lidar_models: Optional[Mapping[int, LidarModel]],
) -> None:
    """Refuse a sweep with points of a lidar that does not spin, by its lidar model.

    A lidar without a lidar model, or with the scan pattern UNKNOWN, is coded: Spindle stores it on a grid of the bound
    where it does not pay off.

    :param point_cloud_features: The per-point features; ``ids`` gives the lidar of every point.
    :param lidar_models: Lidar id -> lidar model of the lidars of the sweep.
    :raises ValueError: For a lidar whose lidar model has another scan pattern than SPINNING or UNKNOWN.
    """
    if not lidar_models:
        return
    ids = (point_cloud_features or {}).get(IDS_FEATURE)
    lidars = set(lidar_models) if ids is None else {int(value) for value in np.unique(np.asarray(ids))}
    for lidar_id in sorted(lidars):
        model = lidar_models.get(lidar_id)
        if model is not None and model.scan_pattern not in (LidarScanPattern.SPINNING, LidarScanPattern.UNKNOWN):
            name = LidarID(lidar_id).name if lidar_id in LidarID._value2member_map_ else str(lidar_id)
            raise ValueError(
                f"Spindle codes spinning lidars only, but lidar {name} ({model.model_name}) has the scan pattern "
                f"{model.scan_pattern.name}. Give it another codec (lidar_codec, with lidar_codec_spinning: spindle)."
            )


def encode_point_cloud_as_spindle_binary(
    point_cloud_3d: npt.NDArray,
    point_cloud_features: Optional[Mapping[str, npt.NDArray]] = None,
    config: Optional[PointCloudCodecConfig] = None,
    sensor_poses: Optional[Mapping[int, Sequence[float]]] = None,
    lidar_models: Optional[Mapping[int, LidarModel]] = None,
) -> bytes:
    """Code a sweep with Spindle.

    :param point_cloud_3d: (N, 3) positions in the ego frame, in the order of the file.
    :param point_cloud_features: The per-point features.
    :param config: Codec settings: ``spindle_bound_m`` and ``spindle_dataset`` (set by the lidar writer).
    :param sensor_poses: Lidar id -> pose (x, y, z, qw, qx, qy, qz) of the lidars in the ego frame.
    :param lidar_models: Lidar id -> lidar model; only used to refuse a lidar that does not spin.
    :return: The blob.
    """
    check_spinning(point_cloud_features, lidar_models)
    config = config if config is not None else PointCloudCodecConfig()
    if not config.spindle_dataset:
        raise ValueError("Spindle needs the dataset of the log (spindle_dataset, which the lidar writer sets).")
    return _spindle().encode_point_cloud(
        np.asarray(point_cloud_3d), dict(point_cloud_features or {}), config, dict(sensor_poses or {})
    )


def load_point_cloud_from_spindle_binary(blob: bytes) -> Tuple[npt.NDArray[np.float32], Dict[str, npt.NDArray]]:
    """Decode a blob of Spindle.

    :param blob: The blob.
    :return: (N, 3) float32 positions in the ego frame, in the order of the input, and the features.
    """
    if bytes(blob[:4]) == UNSUPPORTED_MAGIC:
        raise ValueError(
            "This Spindle blob was written by an unreleased version of py123d (configuration from the LidarModel). "
            "Convert the log again."
        )
    return _spindle().decode_point_cloud(blob)


def spindle_lidar_version() -> str:
    """The installed version of spindle-lidar.

    :return: The version, or "unknown" if the package has no metadata.
    """
    from importlib.metadata import PackageNotFoundError, version

    _spindle()
    try:
        return version("spindle-lidar")
    except PackageNotFoundError:
        return "unknown"
