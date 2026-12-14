"""The codec per lidar on real data: the first sweeps of real logs of every dataset with a lidar are converted with
``codec=spindle`` (Spindle for the spinning lidars, the smaller of kedec and Spindle for the others) and with the
lossless ``ipc_zstd`` as the reference, read back through the scene API and compared.

For every lidar file of a log the test checks that every lidar is there with its :class:`LidarModel` and pose, that
every lidar got the codec it should, that every Spindle point is within the bound of its reference point (at its row,
in the order that Spindle gives back), that every kedec point is within kedec's error of a reference point, that the
number of points and the features (names, dtypes and values) are the same (Spindle: the time within 1 microsecond,
the range within the bound, the intensity with a rank correlation of at least 0.98), and that a second read gives the
same sweeps. It also measures the bits per point of Spindle, of kedec (the reference sweeps coded with kedec, as
``codec=kedec`` would) and of the reference.

The test needs the data, so it is skipped unless the environment variable ``PY123D_LIDAR_DATA_CONFIG`` names a YAML
file with the data roots::

    work_dir: /scratch/me/lidar_codecs    # converted logs and results/<name>.json; default: a temporary folder
    datasets:
      nuscenes:                           # a name of your choice; run one dataset with `pytest -k nuscenes`
        dataset: nuscenes-mini            # the conversion config (py123d/script/config/conversion/dataset)
        dataset_paths:                    # entries of dataset_paths
          nuscenes_data_root: /data/nuscenes
          nuscenes_map_root: /data/nuscenes/maps
        overrides: []                     # more hydra overrides of the conversion
        logs: 2                           # the first logs of the parser
        sweeps: 5                         # the first sweeps of every lidar file of a log
      carla:
        source_logs: /data/lead123d/logs  # logs of 123D (e.g. lead123d), transcoded instead of converted
        logs: 2
        sweeps: 5

Usage::

    PY123D_LIDAR_DATA_CONFIG=data.yaml pytest tests/integration/test_lidar_codecs_on_data.py -k nuscenes

Needs the extra "spindle".
"""

from __future__ import annotations

import itertools
import json
import os
import re
import shutil
import warnings
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, List, Optional

import msgpack
import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pytest
import yaml

CONFIG_ENV = "PY123D_LIDAR_DATA_CONFIG"
VARIANTS = ("reference", "spindle")
# The largest error of Spindle, in meters (spindle_bound_m of the preset codec=spindle), and the float32 rounding.
BOUND_M = 0.02
EPS_M = 1e-5
# The smallest rank correlation of the intensity of Spindle per lidar and sweep (its rule, RULE_RHO of spindle-lidar).
MIN_INTENSITY_RHO = 0.98
# Syncs to read at most per log while waiting for the sweeps of every lidar file.
MAX_SYNCS_PER_SWEEP = 200


def _config() -> Optional[Dict[str, Any]]:
    """The test configuration (see the module docstring), or None if the environment variable is not set."""
    path = os.environ.get(CONFIG_ENV)
    if not path:
        return None
    with open(path) as f:
        return yaml.safe_load(f)


def _dataset_names() -> List[str]:
    config = _config()
    return sorted((config or {}).get("datasets") or {}) or ["no-data"]


@dataclass
class Sweep:
    """A sweep of a lidar file as the scene API reads it, with its stored blob."""

    iteration: int
    timestamp_us: int
    xyz: npt.NDArray[np.float32]
    features: Dict[str, npt.NDArray]
    blob: bytes


@dataclass
class LidarFile:
    """The sweeps of one lidar file of a log."""

    metadata: Any
    description: Optional[Dict[str, Any]]
    sweeps: List[Sweep] = field(default_factory=list)


# ------------------------------------------------------------------------------------------------------------------
# Conversion
# ------------------------------------------------------------------------------------------------------------------


def _convert(entry: Dict[str, Any], variant: str, out: Path) -> List[Path]:
    """Convert the first sweeps of the first logs of a dataset.

    :param entry: The configuration of the dataset.
    :param variant: "reference" (ipc_zstd) or "spindle" (the preset codec=spindle).
    :param out: The data root of the converted logs.
    :return: The log folders.
    """
    from hydra import compose, initialize_config_module
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    from py123d.datatypes.modalities.base_modality import ModalityType
    from py123d.datatypes.sensors.lidar import Lidar
    from py123d.parser.base_dataset_parser import ParsedLidar

    camera_types = (
        ModalityType.CAMERA,
        ModalityType.CAMERA_SEMANTIC,
        ModalityType.CAMERA_INSTANCE,
        ModalityType.CAMERA_DEPTH,
    )
    codec =["++dataset.log_writer_config.lidar_codec=ipc_zstd"] if variant == "reference" else ["codec=spindle"]
    overrides = (
        [f"dataset={entry['dataset']}", f"dataset_paths.py123d_data_root={out}"]
        + ["dataset.log_writer_config.lidar_store_option=binary"]
        + codec
        + [f"++dataset_paths.{key}={value}" for key, value in (entry.get("dataset_paths") or {}).items()]
        + list(entry.get("overrides") or [])
    )
    with initialize_config_module(config_module="py123d.script.config.conversion", version_base=None):
        cfg = compose(config_name="default_conversion", overrides=overrides)
    OmegaConf.set_struct(cfg, False)
    # Only the lidars matter here: no cameras, radars stored as paths, one encoding thread keeps it simple.
    cfg.dataset.log_writer_config.exclude_modality_types = [camera.serialize() for camera in camera_types]
    cfg.dataset.log_writer_config.camera_store_option = "path"
    cfg.dataset.log_writer_config.radar_store_option = "path"
    cfg.dataset.log_writer_config.encode_threads = 1

    parser = instantiate(cfg.dataset.parser)
    num_sweeps = int(entry.get("sweeps", 5))
    folders = []
    for log_parser in parser.get_log_parsers()[: int(entry.get("logs", 1))]:
        writer = instantiate(cfg.dataset.log_writer)
        log_metadata = log_parser.get_log_metadata()
        writer.reset(log_metadata)
        sweeps: Dict[str, int] = {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for sync in itertools.islice(log_parser.iter_modalities_sync(), MAX_SYNCS_PER_SWEEP * num_sweeps):
                writer.write_sync(sync)
                for modality in sync.modalities:
                    if isinstance(modality, (ParsedLidar, Lidar)):
                        key = modality.metadata.modality_key
                        sweeps[key] = sweeps.get(key, 0) + 1
                if sweeps and min(sweeps.values()) >= num_sweeps:
                    break
        writer.close()
        folders.append(out / "logs" / log_metadata.split / log_metadata.log_name)
    return folders


def _preset_log_writer_config(variant: str):
    """The log writer configuration of the presets codec=kedec and codec=spindle (for transcoding).

    :param variant: "reference" (ipc_zstd) or "spindle".
    :return: The :class:`LogWriterConfig`.
    """
    from importlib.resources import files

    from omegaconf import OmegaConf

    from py123d.api.scene.arrow.utils.log_writer_config import LogWriterConfig

    if variant == "reference":
        return LogWriterConfig(lidar_store_option="binary", lidar_codec="ipc_zstd", camera_store_option="path")
    presets = files("py123d.script.config.conversion.codec")
    merged = OmegaConf.merge(
        *[OmegaConf.load(str(presets / name)).dataset.log_writer_config for name in ("kedec.yaml", "spindle.yaml")]
    )
    settings = OmegaConf.to_container(merged, resolve=True)
    settings.update(camera_store_option="path", radar_store_option="path", encode_threads=1)
    return LogWriterConfig(**settings)


def _head_of_log(source: Path, target: Path, num_syncs: int) -> None:
    """Copy a log of 123D with only its first syncs and the lidar rows that they refer to.

    :param source: The log folder.
    :param target: The new log folder.
    :param num_syncs: The syncs to keep.
    """
    target.mkdir(parents=True, exist_ok=True)
    sync = pa.ipc.open_file(str(source / "sync.arrow")).read_all().slice(0, num_syncs)
    for path in source.iterdir():
        table = None
        if path.name == "sync.arrow":
            table = sync
        elif path.name.startswith("lidar.") and path.suffix == ".arrow" and path.stem in sync.column_names:
            rows = [index for index in sync[path.stem].to_pylist() if index is not None]
            table = pa.ipc.open_file(str(path)).read_all().slice(0, max(rows, default=-1) + 1)
        if table is None:
            shutil.copy2(path, target / path.name)
            continue
        with pa.OSFile(str(target / path.name), "wb") as sink:
            with pa.ipc.new_file(sink, table.schema) as writer:
                writer.write_table(table)


def _transcode(entry: Dict[str, Any], variant: str, out: Path) -> List[Path]:
    """Transcode the first sweeps of the first logs of a folder of 123D logs (e.g. lead123d).

    :param entry: The configuration of the dataset (``source_logs``).
    :param variant: "reference" (ipc_zstd) or "spindle".
    :param out: The data root of the new logs.
    :return: The log folders.
    """
    from py123d.api.scene.arrow.transcode import TranscodeConfig, find_logs, transcode_log
    from py123d.parser.lead123d.lead123d_fixes import fix_lidar_metadata_of_logs

    heads = out.parent / "source"
    logs = find_logs(Path(entry["source_logs"]))[: int(entry.get("logs", 1))]
    for split, log_name in logs:
        if not (heads / split / log_name / "sync.arrow").exists():
            source = Path(entry["source_logs"]) / split / log_name
            _head_of_log(source, heads / split / log_name, int(entry.get("sweeps", 5)))
    if entry.get("fix_lead123d", True):
        for split in {split for split, _ in logs}:
            fix_lidar_metadata_of_logs(heads / split)
    config = TranscodeConfig(log_writer_config=_preset_log_writer_config(variant), force=True)
    for split, log_name in logs:
        transcode_log(heads, out / "logs", split, log_name, config)
    return [out / "logs" / split / log_name for split, log_name in logs]


# ------------------------------------------------------------------------------------------------------------------
# Reading
# ------------------------------------------------------------------------------------------------------------------


def _read_lidar_files(log_dir: Path) -> Dict[str, LidarFile]:
    """The lidar files of a log: the sweeps through the scene API, the blobs and codec descriptions from the files.

    :param log_dir: The log folder.
    :return: Modality key -> lidar file.
    """
    from py123d.api.scene.arrow.arrow_scene_api import ArrowSceneAPI
    from py123d.common.io.lidar.point_cloud_codec_registry import CODEC_METADATA_KEY, decode_codec_metadata
    from py123d.datatypes.modalities.base_modality import ModalityType

    scene = ArrowSceneAPI(log_dir)
    files: Dict[str, LidarFile] = {}
    for metadata in scene.get_modality_metadatas_of_type(ModalityType.LIDAR).values():
        key = metadata.modality_key
        table = pa.ipc.open_file(str(log_dir / f"{key}.arrow")).read_all()
        blobs = dict(zip(table[f"{key}.timestamp_us"].to_pylist(), table[f"{key}.data"].to_pylist()))
        description = decode_codec_metadata((table.schema.metadata or {}).get(CODEC_METADATA_KEY))
        sweeps: Dict[int, Sweep] = {}
        for iteration in range(scene.number_of_iterations):
            lidar = scene.get_modality_at_iteration(iteration, ModalityType.LIDAR, metadata.modality_id)
            if lidar is None or lidar.timestamp.time_us in sweeps:
                continue
            timestamp_us = lidar.timestamp.time_us
            features = dict(lidar.point_cloud_features or {})
            sweeps[timestamp_us] = Sweep(iteration, timestamp_us, lidar.point_cloud_3d, features, blobs[timestamp_us])
        files[key] = LidarFile(metadata, description, [sweeps[t] for t in sorted(sweeps)])
    return files


def _lidar_metadatas(metadata) -> Dict[Any, Any]:
    """LidarID -> LidarMetadata of a lidar file."""
    from py123d.datatypes.sensors.lidar import LidarMergedMetadata

    return dict(metadata) if isinstance(metadata, LidarMergedMetadata) else {metadata.lidar_id: metadata}


def _parts(blob: bytes, ids: Optional[npt.NDArray], default_ids: List[int]) -> List[Dict[str, Any]]:
    """The parts of a stored blob: codec, lidar ids, rows of the sweep and the blob of the part.

    :param blob: The stored blob.
    :param ids: The feature ``ids`` of the reference sweep, or None.
    :param default_ids: The lidar ids of a file without the feature ``ids``.
    :return: One part for a plain blob, one per part of a per-lidar blob.
    """
    from py123d.common.io.lidar.per_lidar_codec import is_per_lidar_binary
    from py123d.common.io.lidar.point_cloud_codec_registry import detect_point_cloud_codec

    num_points = len(ids) if ids is not None else None
    if not is_per_lidar_binary(blob):
        present = sorted(int(i) for i in np.unique(ids)) if ids is not None else default_ids
        rows = np.arange(num_points) if num_points is not None else None
        return [{"codec": detect_point_cloud_codec(blob).name, "ids": present, "rows": rows, "blob": blob}]
    head = msgpack.unpackb(bytes(blob[5:]), raw=False)
    runs = np.frombuffer(head["runs"], dtype=np.int32).reshape(-1, 2)
    part_of_row = np.repeat(runs[:, 0], runs[:, 1])
    return [
        {"codec": part["codec"], "ids": part["ids"], "rows": np.flatnonzero(part_of_row == index), "blob": part["blob"]}
        for index, part in enumerate(head["parts"])
    ]


# ------------------------------------------------------------------------------------------------------------------
# Checks
# ------------------------------------------------------------------------------------------------------------------


def _kedec_tolerance(xyz: npt.NDArray) -> npt.NDArray:
    """The largest position error of kedec at the reference points: 2 cm up to about 175 m, then growing with the
    angle step of 0.008 degrees (5.04 cm at 500 m)."""
    distance = np.linalg.norm(xyz.astype(np.float64), axis=1)
    return BOUND_M + 1.0e-4 * np.maximum(distance - 175.0, 0.0) + EPS_M


def _equal(got: npt.NDArray, want: npt.NDArray) -> npt.NDArray:
    """Element-wise equality, with NaN equal to NaN."""
    same = got == want
    if np.issubdtype(want.dtype, np.floating):
        same |= np.isnan(got) & np.isnan(want)
    return same


def _feature_tolerance(name: str) -> Optional[float]:
    """How far a feature of Spindle may be from the reference: 0 for exact, None for the intensity (its rank
    correlation is checked instead)."""
    from py123d.datatypes.sensors.lidar import LidarFeature

    if name == LidarFeature.INTENSITY.serialize():
        return None
    return {
        LidarFeature.TIMESTAMPS.serialize(): 1.0,  # Microseconds (the time step of Spindle's configurations).
        LidarFeature.RANGE.serialize(): BOUND_M + EPS_M,
        LidarFeature.ELONGATION.serialize(): 1e-6,
    }.get(name, 0.0)


def _rank_correlation(got: npt.NDArray, want: npt.NDArray) -> float:
    """The Spearman rank correlation of the decoded and the reference values (1 if the reference is constant)."""
    from scipy.stats import spearmanr

    if len(want) < 2 or np.all(want == want[0]):
        return 1.0 if np.array_equal(got, want) else 0.0
    return float(spearmanr(got.astype(np.float64), want.astype(np.float64))[0])


def _spindle_order(xyz, features, poses, dataset: str) -> npt.NDArray[np.int64]:
    """The reference row of every decoded row of a Spindle blob (the order of the input, except where Spindle's
    configuration of the dataset gives another, e.g. Argoverse 2 up to equal times, PhysicalAI-AV and NCore)."""
    from spindle_lidar import py123d_codec  # pyright: ignore[reportMissingImports]

    if not hasattr(py123d_codec, "spindle_order"):
        return np.arange(len(xyz))
    matrices = {int(key): pose for key, pose in poses.items()}
    return np.asarray(py123d_codec.spindle_order(xyz, features, matrices, dataset), dtype=np.int64)


class DatasetCheck:
    """Compares the converted logs of one dataset and collects the failures and measurements."""

    def __init__(self, name: str, dataset: str, codec_config) -> None:
        self.name = name
        self.dataset = dataset
        self.codec_config = codec_config
        self._failures: Dict[str, List[Any]] = {}
        self.lidars: Dict[str, Dict[str, Any]] = {}
        self.files: Dict[str, Dict[str, Any]] = {}
        self.notes: set = set()

    def fail(self, message: str) -> None:
        """Record a failure; the same failure of several sweeps is counted once, with the first message."""
        key = re.sub(r" @\d+|\d+", "#", message)
        self._failures.setdefault(key, [message, 0])[1] += 1

    @property
    def failures(self) -> List[str]:
        return [
            message if count == 1 else f"{message} (and {count - 1} more)"
            for message, count in self._failures.values()
        ]

    def lidar(self, name: str) -> Dict[str, Any]:
        return self.lidars.setdefault(
            name,
            {"model": None, "codecs": {}, "points": 0, "bytes": 0, "max_error_m": 0.0, "intensity_exact": [0, 0]},
        )

    def check_metadata(self, where: str, reference, spindle) -> None:
        """Every lidar with the same name, pose and lidar model (which every parser now gives)."""
        want, got = _lidar_metadatas(reference), _lidar_metadatas(spindle)
        if set(want) != set(got):
            self.fail(f"{where}: lidars {sorted(i.name for i in got)}, expected {sorted(i.name for i in want)}")
        for lidar_id, metadata in want.items():
            entry = self.lidar(lidar_id.name)
            model = metadata.lidar_model
            entry["model"] = None if model is None else f"{model.model_name} ({model.scan_pattern.name})"
            if model is None:
                self.fail(f"{where}: {lidar_id.name} has no LidarModel")
            if lidar_id not in got:
                continue
            other = got[lidar_id]
            if other.lidar_name != metadata.lidar_name:
                self.fail(f"{where}: {lidar_id.name} named {other.lidar_name!r}, expected {metadata.lidar_name!r}")
            if not np.allclose(other.lidar_to_imu_se3.array, metadata.lidar_to_imu_se3.array, atol=1e-9):
                self.fail(f"{where}: {lidar_id.name} has another pose")
            if (model is None) != (other.lidar_model is None) or (
                model is not None and model.to_dict() != other.lidar_model.to_dict()
            ):
                self.fail(f"{where}: {lidar_id.name} has another LidarModel")

    def check_codecs_of_file(self, where: str, metadata, description: Optional[Dict[str, Any]]) -> Dict[int, str]:
        """The codec of every lidar in the schema: Spindle for the spinning lidars, "smallest" for the others.

        :return: Lidar id -> expected codec.
        """
        from py123d.common.io.lidar.per_lidar_codec import SMALLEST, is_spinning

        expected = {
            int(lidar_id): "spindle" if is_spinning(m.lidar_model) else SMALLEST
            for lidar_id, m in _lidar_metadatas(metadata).items()
        }
        names = {_lidar_name(lidar_id): codec for lidar_id, codec in expected.items()}
        if description is None:
            self.fail(f"{where}: no codec description in the schema")
        elif set(expected.values()) == {"spindle"}:
            if description.get("codec") != "spindle":
                self.fail(f"{where}: codec {description.get('codec')!r} in the schema, expected 'spindle'")
        elif description.get("lidar_codecs") != names:
            self.fail(f"{where}: lidar codecs {description.get('lidar_codecs')} in the schema, expected {names}")
        return expected

    def check_sweep(self, where: str, ref: Sweep, got: Sweep, metadata, expected: Dict[int, str]) -> None:
        """Points, features, codecs and sizes of one sweep against its reference."""
        from py123d.common.io.lidar.per_lidar_codec import SMALLEST
        from py123d.common.io.lidar.point_cloud_codec_registry import encode_point_cloud
        from py123d.datatypes.sensors.lidar import LIDAR_FEATURE_DTYPES, LidarFeature

        where = f"{where} @{ref.timestamp_us}"
        if got.timestamp_us != ref.timestamp_us:
            self.fail(f"{where}: sweep at {got.timestamp_us}, expected {ref.timestamp_us}")
            return
        if len(got.xyz) != len(ref.xyz):
            self.fail(f"{where}: {len(got.xyz)} points, expected {len(ref.xyz)}")
            return
        if set(got.features) != set(ref.features):
            self.fail(f"{where}: features {sorted(got.features)}, expected {sorted(ref.features)}")
        known = {feature.serialize(): dtype for feature, dtype in LIDAR_FEATURE_DTYPES.items()}
        for key, value in ref.features.items():
            if key in known and value.dtype != np.dtype(known[key]):
                self.fail(f"{where}: reference feature {key} is {value.dtype}, LIDAR_FEATURE_DTYPES says {known[key]}")
            if key in got.features and got.features[key].dtype != value.dtype:
                self.fail(f"{where}: feature {key} is {got.features[key].dtype}, expected {value.dtype}")

        lidar_metadatas = _lidar_metadatas(metadata)
        poses = {int(i): m.lidar_to_imu_se3 for i, m in lidar_metadatas.items()}
        models = {int(i): m.lidar_model for i, m in lidar_metadatas.items() if m.lidar_model is not None}
        ids_key = LidarFeature.IDS.serialize()
        ids = ref.features.get(ids_key)
        default_ids = sorted(poses)
        for part in _parts(got.blob, ids, default_ids):
            rows = part["rows"] if part["rows"] is not None else np.arange(len(ref.xyz))
            label = "+".join(_lidar_name(i) for i in part["ids"])
            codec = part["codec"]
            wanted = {expected.get(int(i), "?") for i in part["ids"]}
            if wanted == {"spindle"} and codec != "spindle":
                self.fail(f"{where}: {label} coded with {codec}, expected spindle")
            elif wanted == {SMALLEST}:
                if codec not in ("kedec", "spindle"):
                    self.fail(f"{where}: {label} coded with {codec}, expected the smaller of kedec and spindle")
                else:
                    self._check_smallest(where, label, part, ref, rows, poses, models)
            elif len(wanted) > 1:
                self.fail(f"{where}: one part of lidars {label} with codecs {sorted(wanted)}")
            ref_xyz = ref.xyz[rows]
            ref_features = {key: value[rows] for key, value in ref.features.items()}
            got_xyz = got.xyz[rows]
            got_features = {key: value[rows] for key, value in got.features.items() if key in ref.features}
            if codec == "spindle":
                part_poses = {i: poses[i].transformation_matrix for i in part["ids"] if i in poses}
                order = _spindle_order(ref_xyz, ref_features, part_poses, self.dataset)
                if not np.array_equal(order, np.arange(len(order))):
                    self.notes.add("Spindle gives the points of some sweeps in another order (spindle_order)")
                errors = self._check_spindle_part(
                    where, label, ref_xyz[order], ref_features, got_xyz, got_features, order
                )
            else:
                errors = self._check_kedec_part(where, label, ref_xyz, ref_features, got_xyz, got_features)
            # The error of every lidar of the part, by the lidar of every decoded row.
            decoded_ids = got_features.get(ids_key)
            for lidar_id in part["ids"]:
                entry = self.lidar(_lidar_name(lidar_id))
                mine = decoded_ids == lidar_id if decoded_ids is not None else np.ones(len(errors), dtype=bool)
                if mine.any() and np.isfinite(errors[mine]).any():
                    entry["max_error_m"] = max(entry["max_error_m"], float(np.nanmax(errors[mine])))
                entry["codecs"][codec] = entry["codecs"].get(codec, 0) + 1
                if len(part["ids"]) == 1:
                    entry["points"] += len(rows)
                    entry["bytes"] += len(part["blob"])
            if len(part["ids"]) > 1:
                joined = self.lidars.setdefault(label, {"points": 0, "bytes": 0, "codecs": {}})
                joined["points"] += len(rows)
                joined["bytes"] += len(part["blob"])
                joined["codecs"][codec] = joined["codecs"].get(codec, 0) + 1

        # The reference sweep coded with kedec, as codec=kedec would store it.
        kedec_blob = encode_point_cloud(
            "kedec",
            ref.xyz,
            ref.features,
            config=self.codec_config,
            sensor_poses={i: p.tolist() for i, p in poses.items()},
            lidar_models=models,
        )
        self.add_file_size(where.split(" @")[0], ref, got, len(kedec_blob))

    def _check_smallest(self, where, label, part, ref: Sweep, rows, poses, models) -> None:
        """A lidar of "smallest" keeps the smaller blob of kedec and Spindle (its grid): code its reference points
        with both again and compare."""
        from py123d.common.io.lidar.point_cloud_codec_registry import encode_point_cloud

        lidars = [int(i) for i in part["ids"]]
        xyz = ref.xyz[rows]
        features = {key: value[rows] for key, value in ref.features.items()}
        sizes = {}
        for codec in ("kedec", "spindle"):
            blob = encode_point_cloud(
                codec,
                xyz,
                features,
                config=self.codec_config,
                sensor_poses={i: poses[i].tolist() for i in lidars if i in poses},
                lidar_models={i: models[i] for i in lidars if i in models},
            )
            sizes[codec] = len(blob)
        best = min(sizes, key=lambda codec: (sizes[codec], codec != "kedec"))
        if part["codec"] != best or len(part["blob"]) != sizes[best]:
            self.fail(
                f"{where}: {label} stored with {part['codec']} ({len(part['blob'])} bytes), but kedec gives "
                f"{sizes['kedec']} and spindle {sizes['spindle']} bytes"
            )

    def _check_spindle_part(self, where, label, ref_xyz, ref_features, got_xyz, got_features, order) -> npt.NDArray:
        """Every point within the bound at its row, the features exact (time within 1 microsecond, range within the
        bound) and the intensity with a rank correlation of at least 0.98.

        :return: The error of every point.
        """
        from py123d.datatypes.sensors.lidar import LidarFeature

        errors = np.linalg.norm(got_xyz.astype(np.float64) - ref_xyz.astype(np.float64), axis=1)
        finite = np.isfinite(ref_xyz).all(axis=1)
        if not np.array_equal(np.isfinite(got_xyz).all(axis=1), finite):
            self.fail(f"{where}: {label}: the points that are not finite differ")
        far = finite & ~(errors <= BOUND_M + EPS_M)
        if far.any():
            self.fail(
                f"{where}: {label}: {int(far.sum())} Spindle points beyond {BOUND_M} m (max {errors[far].max():.4f})"
            )
        for key, want in ref_features.items():
            if key not in got_features:
                continue
            want, got = want[order], got_features[key]
            tolerance = _feature_tolerance(key)
            if tolerance is None:
                # Spindle codes the intensity in levels with a rank correlation of at least 0.98 per lidar and sweep.
                ids = got_features.get(LidarFeature.IDS.serialize())
                for lidar_id in np.unique(ids) if ids is not None else [None]:
                    mine = ids == lidar_id if ids is not None else np.ones(len(want), dtype=bool)
                    name = _lidar_name(lidar_id) if lidar_id is not None else label
                    entry = self.lidar(name)
                    entry["intensity_exact"][0] += int(np.sum(got[mine] == want[mine]))
                    entry["intensity_exact"][1] += int(mine.sum())
                    rho = _rank_correlation(got[mine], want[mine])
                    entry["min_intensity_rho"] = min(entry.get("min_intensity_rho", 1.0), round(rho, 4))
                    if rho < MIN_INTENSITY_RHO:
                        self.fail(f"{where}: {name}: rank correlation of the intensity {rho:.4f}")
                continue
            if tolerance == 0:
                bad = ~_equal(got, want)
            else:
                difference = np.abs(got.astype(np.float64) - want.astype(np.float64))
                bad = ~((difference <= tolerance) | (np.isnan(got) & np.isnan(want)))
            if bad.any():
                self.fail(f"{where}: {label}: feature {key} differs at {int(bad.sum())} of {len(want)} points")
        return np.where(finite, errors, np.nan)

    def _check_kedec_part(self, where, label, ref_xyz, ref_features, got_xyz, got_features) -> npt.NDArray:
        """kedec gives the points in its own order: every point within kedec's error of a reference point, and every
        feature the same set of values (kedec keeps them without loss).

        :return: The distance of every decoded point to the nearest reference point.
        """
        from scipy.spatial import cKDTree

        finite_ref = np.isfinite(ref_xyz).all(axis=1)
        finite_got = np.isfinite(got_xyz).all(axis=1)
        errors = np.full(len(got_xyz), np.nan)
        if finite_ref.any() and finite_got.any():
            tree = cKDTree(ref_xyz[finite_ref].astype(np.float64))
            distance, index = tree.query(got_xyz[finite_got].astype(np.float64))
            errors[finite_got] = distance
            tolerance = _kedec_tolerance(ref_xyz[finite_ref][index])
            far = distance > tolerance
            if far.any():
                self.fail(
                    f"{where}: {label}: {int(far.sum())} kedec points beyond kedec's error "
                    f"(max {distance.max():.4f})"
                )
        if finite_ref.sum() != finite_got.sum():
            self.fail(
                f"{where}: {label}: {int(finite_got.sum())} finite kedec points, expected {int(finite_ref.sum())}"
            )
        for key, want in ref_features.items():
            if key in got_features and not np.all(_equal(np.sort(got_features[key]), np.sort(want))):
                self.fail(f"{where}: {label}: feature {key} has other values after kedec")
        return errors

    def add_file_size(self, where: str, ref: Sweep, got: Sweep, kedec_bytes: int) -> None:
        entry = self.files.setdefault(where, {"sweeps": 0, "points": 0, "spindle": 0, "kedec": 0, "reference": 0})
        entry["sweeps"] += 1
        entry["points"] += len(ref.xyz)
        entry["spindle"] += len(got.blob)
        entry["kedec"] += kedec_bytes
        entry["reference"] += len(ref.blob)

    def check_again(self, where: str, first: Sweep, second: Sweep) -> None:
        """A second read gives the same sweep."""
        same = np.array_equal(first.xyz, second.xyz, equal_nan=True) and set(first.features) == set(second.features)
        same = same and all(np.all(_equal(second.features[k], v)) for k, v in first.features.items())
        if not same:
            self.fail(f"{where} @{first.timestamp_us}: a second read gives another sweep")

    def check_lidar_api(self, where: str, scene, sweep: Sweep, metadata) -> None:
        """For a merged file, get_lidar_at_iteration of one lidar gives the points of that lidar."""
        from py123d.datatypes.sensors.lidar import LidarFeature, LidarMergedMetadata

        if not isinstance(metadata, LidarMergedMetadata):
            return
        ids = sweep.features.get(LidarFeature.IDS.serialize())
        for lidar_id in metadata:
            lidar = scene.get_lidar_at_iteration(sweep.iteration, lidar_id)
            mask = ids == int(lidar_id) if ids is not None else None
            if mask is None or not mask.any():
                continue
            if lidar is None or not np.array_equal(lidar.point_cloud_3d, sweep.xyz[mask], equal_nan=True):
                self.fail(f"{where}: get_lidar_at_iteration({lidar_id.name}) does not give the points of that lidar")

    def summary(self) -> Dict[str, Any]:
        files = {
            key: {
                **value,
                "bpp": {v: round(8 * value[v] / max(value["points"], 1), 2) for v in ("spindle", "kedec", "reference")},
            }
            for key, value in self.files.items()
        }
        lidars = {}
        for name, entry in self.lidars.items():
            out = {k: v for k, v in entry.items() if k not in ("bytes", "intensity_exact")}
            if entry.get("points"):
                out["bpp"] = round(8 * entry["bytes"] / entry["points"], 2)
            if entry.get("intensity_exact", [0, 0])[1]:
                out["intensity_exact_share"] = round(entry["intensity_exact"][0] / entry["intensity_exact"][1], 4)
            if "max_error_m" in out:
                out["max_error_m"] = round(out["max_error_m"], 5)
            lidars[name] = out
        total = {v: sum(f[v] for f in self.files.values()) for v in ("spindle", "kedec", "reference", "points")}
        return {
            "name": self.name,
            "dataset": self.dataset,
            "passed": not self.failures,
            "bpp": {v: round(8 * total[v] / max(total["points"], 1), 2) for v in ("spindle", "kedec", "reference")},
            "points": total["points"],
            "files": files,
            "lidars": lidars,
            "notes": sorted(self.notes),
            "failures": self.failures,
        }


def _lidar_name(lidar_id: int) -> str:
    from py123d.datatypes.sensors.lidar import LidarID

    return LidarID(int(lidar_id)).name


# ------------------------------------------------------------------------------------------------------------------
# Test
# ------------------------------------------------------------------------------------------------------------------


@pytest.mark.skipif(_config() is None, reason=f"needs the data roots in a YAML file named by ${CONFIG_ENV}")
@pytest.mark.parametrize("name", _dataset_names())
def test_lidar_codecs_on_data(name: str, tmp_path: Path) -> None:
    """Convert the first sweeps of a dataset with codec=spindle and losslessly, read them back and compare."""
    pytest.importorskip("spindle_lidar")
    from py123d.api.scene.arrow.arrow_scene_api import ArrowSceneAPI
    from py123d.common.io.lidar.point_cloud_codec_config import PointCloudCodecConfig

    config = _config() or {}
    entry = (config.get("datasets") or {}).get(name)
    if entry is None:
        pytest.skip(f"no dataset {name} in ${CONFIG_ENV}")
    work = Path(config.get("work_dir") or tmp_path) / name
    shutil.rmtree(work, ignore_errors=True)
    run = _transcode if entry.get("source_logs") else _convert
    logs = {variant: run(entry, variant, work / variant) for variant in VARIANTS}
    assert logs["reference"], f"{name}: no logs converted"

    preset = _preset_log_writer_config("spindle").lidar_codec_config
    check: Optional[DatasetCheck] = None
    for ref_dir, spd_dir in zip(logs["reference"], logs["spindle"]):
        dataset = ArrowSceneAPI(ref_dir).get_log_metadata().dataset
        if check is None:
            assert isinstance(preset, PointCloudCodecConfig)
            check = DatasetCheck(name, dataset, replace(preset, spindle_dataset=dataset))
        reference, spindle = _read_lidar_files(ref_dir), _read_lidar_files(spd_dir)
        if set(reference) != set(spindle):
            check.fail(f"{spd_dir.name}: lidar files {sorted(spindle)}, expected {sorted(reference)}")
        again = _read_lidar_files(spd_dir)
        scene = ArrowSceneAPI(spd_dir)
        for key, ref_file in reference.items():
            if key not in spindle:
                continue
            where = f"{spd_dir.name}/{key}"
            spd_file = spindle[key]
            check.check_metadata(where, ref_file.metadata, spd_file.metadata)
            expected = check.check_codecs_of_file(where, spd_file.metadata, spd_file.description)
            if not ref_file.sweeps:
                check.fail(f"{where}: no sweeps")
            if len(spd_file.sweeps) != len(ref_file.sweeps):
                check.fail(f"{where}: {len(spd_file.sweeps)} sweeps, expected {len(ref_file.sweeps)}")
            for ref_sweep, spd_sweep, again_sweep in zip(ref_file.sweeps, spd_file.sweeps, again[key].sweeps):
                check.check_sweep(where, ref_sweep, spd_sweep, spd_file.metadata, expected)
                check.check_again(where, spd_sweep, again_sweep)
            if spd_file.sweeps:
                check.check_lidar_api(where, scene, spd_file.sweeps[0], spd_file.metadata)

    assert check is not None
    summary = check.summary()
    results = Path(config.get("work_dir") or tmp_path) / "results"
    results.mkdir(parents=True, exist_ok=True)
    with open(results / f"{name}.json", "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "failures"}, indent=1))
    assert summary["points"] > 0, f"{name}: no points"
    assert not check.failures, f"{name}: {len(check.failures)} failures:\n" + "\n".join(check.failures[:40])
