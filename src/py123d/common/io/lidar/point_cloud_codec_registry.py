"""Registry of the binary point-cloud codecs of the Lidar and Radar writers and readers.

Each codec has a name (the value of ``LogWriterConfig.lidar_codec`` or ``radar_codec``), a test of its magic bytes,
an encoder and a decoder. Readers detect the codec of a blob from its first bytes, so a log can mix codecs and old
logs stay readable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, FrozenSet, Mapping, Optional, Sequence, Tuple

import numpy as np
import numpy.typing as npt

from py123d.common.io.codec_metadata import CODEC_METADATA_KEY, decode_codec_metadata, encode_codec_metadata
from py123d.common.io.lidar.draco_lidar_io import (
    encode_point_cloud_as_draco_binary,
    is_draco_binary,
    load_point_cloud_from_draco_binary,
)
from py123d.common.io.lidar.ipc_lidar_io import (
    encode_point_cloud_as_ipc_binary,
    is_ipc_binary,
    load_point_cloud_from_ipc_binary,
)
from py123d.common.io.lidar.kedec_lidar_io import (
    KEDEC_VERSION,
    encode_point_cloud_as_kedec_binary,
    is_kedec_binary,
    load_point_cloud_from_kedec_binary,
)
from py123d.common.io.lidar.laz_lidar_io import (
    encode_point_cloud_as_laz_binary,
    is_laz_binary,
    load_point_cloud_from_laz_binary,
)
from py123d.common.io.lidar.per_lidar_codec import (
    PER_LIDAR_VERSION,
    is_per_lidar_binary,
    load_point_cloud_from_per_lidar_binary,
)
from py123d.common.io.lidar.point_cloud_codec_config import PointCloudCodecConfig
from py123d.common.io.lidar.spindle_lidar_io import (
    encode_point_cloud_as_spindle_binary,
    is_spindle_binary,
    load_point_cloud_from_spindle_binary,
    spindle_lidar_version,
)
from py123d.datatypes.sensors.lidar import LidarModel

PointCloud = Tuple[npt.NDArray[np.float32], Optional[Dict[str, npt.NDArray]]]
SensorPoses = Mapping[int, Sequence[float]]

__all__ = [
    "CODEC_METADATA_KEY",
    "PointCloudCodec",
    "decode_codec_metadata",
    "decode_point_cloud",
    "detect_point_cloud_codec",
    "encode_codec_metadata",
    "encode_point_cloud",
    "get_point_cloud_codec",
    "point_cloud_codec_metadata",
    "point_cloud_codec_names",
    "register_point_cloud_codec",
]


@dataclass(frozen=True)
class PointCloudCodec:
    """One binary point-cloud codec.

    :param name: The name used in the log writer configuration.
    :param is_binary: Tests whether a blob was written by this codec (from its magic bytes).
    :param encode: ``encode(xyz, features, config, sensor_poses) -> bytes``.
    :param decode: ``decode(blob) -> (xyz, features)``.
    :param modalities: The modality types that may use the codec (``"lidar"``, ``"radar"``).
    :param version: The format version recorded in the schema metadata, or None.
    :param uses_lidar_models: Whether ``encode`` takes the Lidar models as a fifth argument (Spindle, to refuse a lidar
        that does not spin).
    """

    name: str
    is_binary: Callable[[bytes], bool]
    encode: Callable[..., bytes]
    decode: Callable[[bytes], PointCloud]
    modalities: FrozenSet[str] = frozenset({"lidar", "radar"})
    version: Optional[int] = None
    uses_lidar_models: bool = False


def _ipc_encoder(codec: Optional[str]) -> Callable[..., bytes]:
    def encode(xyz, features=None, config=None, sensor_poses=None) -> bytes:
        return encode_point_cloud_as_ipc_binary(xyz, features, codec=codec)  # type: ignore[arg-type]

    return encode


def _draco_encode(xyz, features=None, config=None, sensor_poses=None) -> bytes:
    return encode_point_cloud_as_draco_binary(xyz, features, config=config)


def _laz_encode(xyz, features=None, config=None, sensor_poses=None) -> bytes:
    return encode_point_cloud_as_laz_binary(xyz, features, config=config)


def _per_lidar_encode(xyz, features=None, config=None, sensor_poses=None) -> bytes:
    raise ValueError(
        "The per-lidar blob is written by the lidar writer when its lidars use different codecs "
        "(py123d.common.io.lidar.per_lidar_codec); it cannot be chosen as a codec."
    )


_REGISTRY: Dict[str, PointCloudCodec] = {}


def register_point_cloud_codec(codec: PointCloudCodec) -> None:
    """Add a codec to the registry (the name must be new)."""
    if codec.name in _REGISTRY:
        raise ValueError(f"A point-cloud codec named {codec.name!r} is already registered.")
    _REGISTRY[codec.name] = codec


for _codec in (
    PointCloudCodec("laz", is_laz_binary, _laz_encode, load_point_cloud_from_laz_binary),
    PointCloudCodec("draco", is_draco_binary, _draco_encode, load_point_cloud_from_draco_binary),
    PointCloudCodec("ipc_zstd", is_ipc_binary, _ipc_encoder("zstd"), load_point_cloud_from_ipc_binary),
    PointCloudCodec("ipc_lz4", is_ipc_binary, _ipc_encoder("lz4"), load_point_cloud_from_ipc_binary),
    PointCloudCodec("ipc", is_ipc_binary, _ipc_encoder(None), load_point_cloud_from_ipc_binary),
    PointCloudCodec(
        "kedec",
        is_kedec_binary,
        encode_point_cloud_as_kedec_binary,
        load_point_cloud_from_kedec_binary,
        modalities=frozenset({"lidar", "radar"}),
        version=KEDEC_VERSION,
    ),
    # Optional extra "spindle": spindle-lidar is imported on the first encode or decode. Version 1: the blobs of
    # spindle-lidar 1.x (each blob also stores its own layout version). The lidar writer gives Spindle the spinning
    # lidars (LogWriterConfig.lidar_codec_spinning); it refuses a lidar whose lidar model does not spin.
    PointCloudCodec(
        "spindle",
        is_spindle_binary,
        encode_point_cloud_as_spindle_binary,
        load_point_cloud_from_spindle_binary,
        modalities=frozenset({"lidar"}),
        version=1,
        uses_lidar_models=True,
    ),
    # The sweep of a merged lidar file whose lidars use different codecs: a blob of every codec in one blob. Written
    # only by the lidar writer, so no modality may choose it; readers detect it by its magic bytes.
    PointCloudCodec(
        "per_lidar",
        is_per_lidar_binary,
        _per_lidar_encode,
        load_point_cloud_from_per_lidar_binary,
        modalities=frozenset(),
        version=PER_LIDAR_VERSION,
    ),
):
    register_point_cloud_codec(_codec)


def point_cloud_codec_names(modality: str) -> FrozenSet[str]:
    """The names of the codecs that a modality type (``"lidar"`` or ``"radar"``) may use."""
    return frozenset(name for name, codec in _REGISTRY.items() if modality in codec.modalities)


def get_point_cloud_codec(name: str) -> PointCloudCodec:
    """The registered codec of the given name.

    :raises ValueError: If no codec of that name is registered.
    """
    codec = _REGISTRY.get(name)
    if codec is None:
        raise ValueError(f"Unknown point-cloud codec {name!r}; registered: {sorted(_REGISTRY)}.")
    return codec


def encode_point_cloud(
    name: str,
    point_cloud_3d: npt.NDArray,
    point_cloud_features: Optional[Mapping[str, npt.NDArray]] = None,
    config: Optional[PointCloudCodecConfig] = None,
    sensor_poses: Optional[SensorPoses] = None,
    lidar_models: Optional[Mapping[int, LidarModel]] = None,
) -> bytes:
    """Encode a point cloud with the named codec.

    :param name: The codec name.
    :param point_cloud_3d: (N, 3) positions.
    :param point_cloud_features: Optional per-point features.
    :param config: Codec settings; defaults to :class:`PointCloudCodecConfig`.
    :param sensor_poses: Sensor id -> pose (x, y, z, qw, qx, qy, qz) of the sensors in the frame of the points;
        used by codecs that code positions around the sensor (kedec), ignored by the others.
    :param lidar_models: Lidar id -> :class:`~py123d.datatypes.sensors.lidar.LidarModel` of the lidars that have
        one; Spindle refuses a lidar whose model does not spin, the other codecs ignore them.
    :return: The blob.
    """
    codec = get_point_cloud_codec(name)
    if codec.uses_lidar_models:
        return codec.encode(point_cloud_3d, point_cloud_features, config, sensor_poses, lidar_models)
    return codec.encode(point_cloud_3d, point_cloud_features, config, sensor_poses)


def detect_point_cloud_codec(blob: bytes) -> PointCloudCodec:
    """The codec of a blob, from its magic bytes (for the IPC variants: the first registered one).

    :raises ValueError: If no registered codec recognizes the blob.
    """
    for codec in _REGISTRY.values():
        if codec.is_binary(blob):
            return codec
    raise ValueError("Unknown point-cloud binary format (not one of: " + ", ".join(sorted(_REGISTRY)) + ").")


def decode_point_cloud(blob: bytes) -> PointCloud:
    """Decode a blob of any registered codec into (xyz, features)."""
    return detect_point_cloud_codec(blob).decode(blob)


def point_cloud_codec_metadata(name: str, config: Optional[PointCloudCodecConfig]) -> Dict[str, Any]:
    """The codec description written into the schema metadata of an Arrow file (key ``codec``).

    :param name: The codec name.
    :param config: The codec settings used.
    :return: A JSON-serializable mapping with the codec name, format version, writer and the kedec or Spindle
        settings.
    """
    from py123d import __version__

    codec = get_point_cloud_codec(name)
    config = config if config is not None else PointCloudCodecConfig()
    description: Dict[str, Any] = {"codec": name, "version": codec.version, "encoder": f"py123d {__version__}"}
    if name == "spindle":
        description["encoder"] += f", spindle-lidar {spindle_lidar_version()}"
    if name in ("kedec", "spindle"):
        description["options"] = {
            key: getattr(config, key) for key in config.__dataclass_fields__ if key.startswith(f"{name}_")
        }
    return description
