"""The Spindle lidar codec (Holger Caesar, https://github.com/nightrome/spindle-lidar), an optional extra.

Spindle codes the sweep of a spinning lidar on its grid of firings and lasers, every point within a bound (2 cm by
default). The codec and its adapter to 123D live in the package spindle-lidar (``pip install "py123d[spindle]"``,
Python 3.10 or newer). This module only connects the adapter (``spindle_lidar.py123d_codec``) to the point-cloud codec
registry: it tests the magic bytes of a blob without the package, and imports the package on the first sweep that is
encoded or decoded.

The adapter decides how to code every lidar of a sweep: with the Spindle configuration that is shipped for the dataset
and lidar (``spindle_dataset``, the dataset of the log), else with one fitted on the first sweep of that lidar (and
carried in the blob), else on a plain grid of the bound where Spindle does not pay off. The decoded points are within
the bound and in the order of the input, except for AV2 (points of the same time come back sorted) and NCore and
PhysicalAI-AV (sorted by lidar, time and laser, as the order of their original data carries no information). The time
of every point is kept within 1 microsecond, the intensity with a rank correlation of at least 0.98 per sweep, and the
other features exactly (a range within the bound).

Spindle is made for spinning lidars, but it codes every lidar: one that does not spin ends up on its grid of the
bound (or with a shipped configuration of that lidar). The lidar writer gives Spindle the spinning lidars, and the
other lidars only to compare it with kedec and keep the smaller blob (``lidar_codec_nonspinning: smallest``, see
:mod:`py123d.common.io.lidar.per_lidar_codec`). Of the :class:`~py123d.datatypes.sensors.lidar.LidarModel`, only the
scan pattern is used: a lidar whose model says that it does not spin is stored on the grid at once
(``spindle_grid_lidars`` of the adapter), without the fit of a configuration, which takes seconds per sweep and loses
to the grid on such a lidar.
"""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import numpy.typing as npt

from py123d.common.io.lidar.per_lidar_codec import is_spinning
from py123d.common.io.lidar.point_cloud_codec_config import PointCloudCodecConfig
from py123d.datatypes.sensors.lidar import LidarModel

# The magic bytes of the blobs of the adapter of spindle-lidar (b"SPDL": blobs written before spindle-lidar 1.0.0).
SPINDLE_MAGICS = (b"SP3D", b"SPDL")
# Blobs of an unreleased first version of this module, which built the configuration from the LidarModel.
UNSUPPORTED_MAGIC = b"SPLM"


def _spindle():
    """The 123D adapter of the package spindle-lidar."""
    try:
        from spindle_lidar import py123d_codec  # pyright: ignore[reportMissingImports]
    except ImportError as error:
        raise ImportError(
            'The Spindle lidar codec needs the package spindle-lidar (Python 3.10 or newer): pip install "py123d[spindle]"'
        ) from error
    if not hasattr(py123d_codec, "encode_point_cloud"):
        raise ImportError(
            'The Spindle lidar codec needs spindle-lidar 1.1.1 or newer: pip install -U "py123d[spindle]"'
        )
    return py123d_codec


def is_spindle_binary(blob: bytes) -> bool:
    """Whether a blob was written by Spindle (from its magic bytes; needs no spindle-lidar).

    :param blob: The blob.
    :return: True for a blob of Spindle.
    """
    return bytes(blob[:4]) in SPINDLE_MAGICS + (UNSUPPORTED_MAGIC,)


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
    :param lidar_models: Lidar id -> lidar model; a lidar whose model says that it does not spin is stored on the grid.
    :return: The blob.
    """
    config = config if config is not None else PointCloudCodecConfig()
    if not config.spindle_dataset:
        raise ValueError("Spindle needs the dataset of the log (spindle_dataset, which the lidar writer sets).")
    models = lidar_models or {}
    grid = tuple(sorted(int(key) for key, model in models.items() if model is not None and not is_spinning(model)))
    settings = SimpleNamespace(**dataclasses.asdict(config), spindle_grid_lidars=grid) if grid else config
    return _spindle().encode_point_cloud(
        np.asarray(point_cloud_3d), dict(point_cloud_features or {}), settings, dict(sensor_poses or {})
    )


def load_point_cloud_from_spindle_binary(blob: bytes) -> Tuple[npt.NDArray[np.float32], Dict[str, npt.NDArray]]:
    """Decode a blob of Spindle.

    :param blob: The blob.
    :return: (N, 3) float32 positions in the ego frame, and the features (in the order of the input, except for
        the datasets named in the module docstring).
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
