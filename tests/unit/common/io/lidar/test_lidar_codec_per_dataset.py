"""A round trip through the lidar writer and reader for every dataset of 123D with a lidar, on a synthetic sweep shaped
like the lidars of that dataset (their lidar ids, lidar models, poses, features and dtypes, and how the parser stores
them: one merged file or one file per lidar).

Every sweep is written twice: with the preset ``codec=spindle`` (Spindle for the spinning lidars, for the others the
smaller blob of kedec and Spindle) and with kedec alone. The tests check that every point comes back within 2 cm,
every feature with its dtype (the intensity with its ranks for Spindle), the order of the rows where Spindle keeps it,
and the codec of every lidar. The Spindle round trips need spindle-lidar and are skipped without it."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import msgpack
import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pytest
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

from py123d.common.io.lidar.per_lidar_codec import SMALLEST, is_per_lidar_binary
from py123d.common.io.lidar.point_cloud_codec_registry import (
    CODEC_METADATA_KEY,
    decode_codec_metadata,
    detect_point_cloud_codec,
)
from py123d.datatypes import Timestamp
from py123d.datatypes.metadata.log_metadata import LogMetadata
from py123d.datatypes.sensors.lidar import (
    LIDAR_FEATURE_DTYPES,
    Lidar,
    LidarFeature,
    LidarID,
    LidarMergedMetadata,
    LidarMetadata,
    LidarModel,
    LidarScanPattern,
)
from py123d.geometry import PoseSE3

BOUND = 0.02
T0_US = 1_700_000_000_000_000
SWEEP_US = 100_000

IDS = LidarFeature.IDS
INTENSITY = LidarFeature.INTENSITY
CHANNEL = LidarFeature.CHANNEL
TIMESTAMPS = LidarFeature.TIMESTAMPS
RANGE = LidarFeature.RANGE
ELONGATION = LidarFeature.ELONGATION
COLUMN = LidarFeature.COLUMN
SENSOR = LidarFeature.SENSOR
RADIAL_VELOCITY = LidarFeature.RADIAL_VELOCITY
REFLECTIVITY = LidarFeature.REFLECTIVITY
RETURN_INDEX = LidarFeature.RETURN_INDEX

# Datasets whose Spindle blobs do not keep the order of the rows: PhysicalAI-AV and NCore (sorted by lidar, time and
# laser, as their order carries no information) and Argoverse 2 (the points of a time sorted by lidar and laser).
SPINDLE_REORDERS = {"physical-ai-av", "ncore", "av2-sensor"}


@dataclass(frozen=True)
class SyntheticLidar:
    """A lidar of a dataset and the synthetic sweep it gives.

    :param lidar_id: The lidar id.
    :param model: The lidar model, as the parser sets it (None for none).
    :param features: The features of the points, as the parser loads them.
    :param num_lasers: The number of lasers (rows) of the sweep.
    :param firings: The number of firings (columns) of the sweep.
    :param pose: The pose of the lidar in the ego frame (x, y, z, qw, qx, qy, qz), where its points come from.
    :param metadata_pose: The pose in the metadata, if the parser gives another one (nuPlan, nuReasoning: identity).
    :param elevations_deg: The highest and lowest elevation, if the lidar model gives none.
    :param distance_m: The mean distance of the wall around the lidar.
    :param by_firing: Whether the points come firing by firing (else laser by laser).
    :param dropout: The share of missing returns.
    :param sensors_to_imu_se3: The poses of the sensors of a joined stream (TruckDrive Aevas).
    """

    lidar_id: LidarID
    model: Optional[LidarModel]
    features: Tuple[LidarFeature, ...]
    num_lasers: int
    firings: int
    pose: Tuple[float, ...] = (0.0, 0.0, 1.8, 1.0, 0.0, 0.0, 0.0)
    metadata_pose: Optional[Tuple[float, ...]] = None
    elevations_deg: Tuple[float, float] = (10.0, -25.0)
    distance_m: float = 15.0
    by_firing: bool = True
    dropout: float = 0.03
    sensors_to_imu_se3: Optional[Dict[int, PoseSE3]] = None

    @property
    def spinning(self) -> bool:
        return self.model is not None and self.model.scan_pattern == LidarScanPattern.SPINNING

    def metadata(self) -> LidarMetadata:
        return LidarMetadata(
            lidar_name=self.lidar_id.serialize(),
            lidar_id=self.lidar_id,
            lidar_to_imu_se3=PoseSE3.from_list(list(self.metadata_pose or self.pose)),
            lidar_model=self.model,
            sensors_to_imu_se3=self.sensors_to_imu_se3,
        )


@dataclass(frozen=True)
class DatasetCase:
    """The lidar files of a dataset: every entry is one file, of one lidar or merged of several."""

    dataset: str
    files: Tuple[Tuple[SyntheticLidar, ...], ...]
    merged: bool = True

    def __str__(self) -> str:
        return self.dataset


def _sweep_of(lidar: SyntheticLidar, seed: int) -> Tuple[npt.NDArray[np.float32], Dict[str, npt.NDArray]]:
    """The synthetic sweep of a lidar in the ego frame: a wall around a spinning lidar (a patch in front of one that
    does not spin), one row per laser, one column per firing, a few returns missing."""
    rng = np.random.default_rng(seed)
    if lidar.model is not None and lidar.model.laser_elevations is not None:
        elevation = np.asarray(lidar.model.laser_elevations, dtype=np.float64)
    else:
        elevation = np.radians(np.linspace(*lidar.elevations_deg, lidar.num_lasers))
    if lidar.spinning:
        azimuth = np.pi - 2 * np.pi * (np.arange(lidar.firings) + 0.5) / lidar.firings
    else:
        azimuth = np.radians(np.linspace(50.0, -50.0, lidar.firings))
    column, laser = np.meshgrid(np.arange(lidar.firings), np.arange(len(elevation)), indexing="ij")
    if not lidar.by_firing:
        column, laser = column.T, laser.T
    column, laser = column.ravel(), laser.ravel()
    keep = rng.random(len(column)) >= lidar.dropout
    column, laser = column[keep], laser[keep]
    # Distances of 12 m and more: the points of a laser are more than 4 cm apart, so that the decoded points of kedec
    # can be matched to their rows by the nearest point.
    distance = lidar.distance_m + 3.0 * np.sin(3 * azimuth[column]) + rng.normal(0.0, 0.01, len(column))
    local = np.column_stack(
        [
            distance * np.cos(azimuth[column]) * np.cos(elevation[laser]),
            distance * np.sin(azimuth[column]) * np.cos(elevation[laser]),
            distance * np.sin(elevation[laser]),
        ]
    )
    matrix = PoseSE3.from_list(list(lidar.pose)).transformation_matrix
    points = (local @ matrix[:3, :3].T + matrix[:3, 3]).astype(np.float32)

    num_points = len(points)
    values = {
        IDS: np.full(num_points, int(lidar.lidar_id)),
        INTENSITY: rng.integers(0, 256, num_points),
        CHANNEL: laser,
        TIMESTAMPS: T0_US + (column * SWEEP_US) // lidar.firings,
        RANGE: np.linalg.norm(local, axis=1),
        ELONGATION: np.round(rng.uniform(0.0, 1.5, num_points) * 128) / 128,
        COLUMN: column,
        SENSOR: 1 + (column * 7) // lidar.firings,
        RADIAL_VELOCITY: np.round(rng.normal(0.0, 3.0, num_points), 3),
        REFLECTIVITY: np.round(rng.uniform(0.0, 300.0, num_points), 2),
        RETURN_INDEX: rng.random(num_points) < 0.1,
    }
    features = {
        feature.serialize(): values[feature].astype(LIDAR_FEATURE_DTYPES[feature]) for feature in lidar.features
    }
    return points, features


def _merged_sweep(lidars: Tuple[SyntheticLidar, ...], seed: int):
    """The sweep of a lidar file: the sweeps of its lidars one after the other."""
    sweeps = [_sweep_of(lidar, seed + index) for index, lidar in enumerate(lidars)]
    xyz = np.concatenate([points for points, _ in sweeps])
    features = {key: np.concatenate([values[key] for _, values in sweeps]) for key in sweeps[0][1]}
    if RANGE.serialize() in features and len(lidars) > 1 and lidars[0].lidar_id == LidarID.LIDAR_TOP:
        # nuReasoning gives the range for the points of the top lidar only, NaN for the others.
        features[RANGE.serialize()][len(sweeps[0][0]) :] = np.nan
    return xyz, features


# The lidar models and poses of the parsers, read from their constants where these need no data.


def _cases() -> List[DatasetCase]:
    from py123d.parser.av2.utils.av2_constants import AV2_LIDAR_MODEL
    from py123d.parser.griffin.utils.griffin_constants import GRIFFIN_LIDAR_MODEL
    from py123d.parser.kitscenes.kitscenes_constants import (
        KITSCENES_LIDAR_MODELS,
        KITSCENES_TOP_LIDAR_MODEL_OT128,
        LIDAR_ID_MAPPING,
    )
    from py123d.parser.kitti360.utils.kitti360_constants import KITTI360_LIDAR_MODEL
    from py123d.parser.lead123d.lead123d_fixes import LEAD123D_LIDAR_MODEL, LEAD123D_LIDAR_XYZ
    from py123d.parser.ncore.utils.ncore_helper import get_ncore_lidar_model
    from py123d.parser.nuplan.utils.nuplan_constants import NUPLAN_LIDAR_MODELS
    from py123d.parser.nureasoning.utils.nureasoning_constants import NUREASONING_LIDAR_MODELS
    from py123d.parser.nuscenes.utils.nuscenes_constants import NUSCENES_LIDAR_MODEL
    from py123d.parser.once.utils.once_constants import ONCE_LIDAR_MERGED_METADATA
    from py123d.parser.pandaset.utils.pandaset_constants import PANDASET_LIDAR_MERGED_METADATA
    from py123d.parser.physical_ai_av.utils.physical_ai_av_constants import hyperion_lidar_model
    from py123d.parser.truckdrive.truckdrive_constants import (
        AEVA_LIDAR_ID,
        AEVA_LIDAR_MODEL,
        OUSTER_LIDAR_ID_MAPPING,
        OUSTER_LIDAR_MODELS,
    )
    from py123d.parser.zod.utils.zod_constants import ZOD_LIDAR_MODELS

    class _NoIntrinsics:
        def get_lidar_model_parameters(self, sensor_id):
            raise KeyError(sensor_id)

    top, down = LidarID.LIDAR_TOP, LidarID.LIDAR_DOWN
    basic = (IDS, INTENSITY)
    ring = (IDS, INTENSITY, CHANNEL)
    timed = (IDS, INTENSITY, CHANNEL, TIMESTAMPS)
    identity = (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)
    pandaset = {lidar_id: metadata.lidar_model for lidar_id, metadata in PANDASET_LIDAR_MERGED_METADATA.items()}
    pandaset_front_pose = tuple(PANDASET_LIDAR_MERGED_METADATA[LidarID.LIDAR_FRONT].lidar_to_imu_se3.tolist())
    pandaset_top_pose = tuple(PANDASET_LIDAR_MERGED_METADATA[top].lidar_to_imu_se3.tolist())
    hyperion = hyperion_lidar_model(None)
    yaw_90 = (0.7071067811865476, 0.0, 0.0, 0.7071067811865475)
    return [
        DatasetCase(
            "av2-sensor",
            (
                (
                    SyntheticLidar(top, AV2_LIDAR_MODEL, timed, 32, 300, pose=(1.35, 0.0, 1.95, 1.0, 0.0, 0.0, 0.0)),
                    SyntheticLidar(down, AV2_LIDAR_MODEL, timed, 32, 300, pose=(1.35, 0.0, 1.75, 0.0, 1.0, 0.0, 0.0)),
                ),
            ),
        ),
        DatasetCase(
            "carla",
            ((SyntheticLidar(top, LEAD123D_LIDAR_MODEL, basic, 64, 200, pose=(*LEAD123D_LIDAR_XYZ, *yaw_90)),),),
        ),
        DatasetCase(
            "griffin",
            ((SyntheticLidar(top, GRIFFIN_LIDAR_MODEL, basic, 80, 120, pose=(0.0, 0.0, 2.0) + identity[3:]),),),
        ),
        DatasetCase(
            "kitscenes",
            (
                (SyntheticLidar(top, KITSCENES_TOP_LIDAR_MODEL_OT128, timed + (COLUMN, RETURN_INDEX), 128, 60),),
                (
                    SyntheticLidar(
                        LIDAR_ID_MAPPING["lidar_corner_left"],
                        KITSCENES_LIDAR_MODELS["lidar_corner_left"],
                        timed + (COLUMN, RETURN_INDEX),
                        32,
                        150,
                        pose=(2.5, 0.8, 1.0, 1.0, 0.0, 0.0, 0.0),
                    ),
                ),
                (
                    SyntheticLidar(
                        LIDAR_ID_MAPPING["lidar_front"],
                        KITSCENES_LIDAR_MODELS["lidar_front"],
                        timed,
                        40,
                        100,
                        pose=(3.0, 0.0, 0.8, 1.0, 0.0, 0.0, 0.0),
                        elevations_deg=(10.0, -12.0),
                    ),
                ),
            ),
            merged=False,
        ),
        DatasetCase(
            "kitti360",
            ((SyntheticLidar(top, KITTI360_LIDAR_MODEL, basic, 64, 100, pose=(0.8, 0.3, 1.7) + identity[3:]),),),
        ),
        DatasetCase(
            "ncore",
            (
                (
                    SyntheticLidar(
                        top, get_ncore_lidar_model(_NoIntrinsics()), (INTENSITY, TIMESTAMPS, CHANNEL, COLUMN), 128, 50
                    ),
                ),
            ),
        ),
        DatasetCase(
            "nuplan",
            (
                tuple(
                    SyntheticLidar(
                        lidar_id,
                        model,
                        ring,
                        model.num_lasers,
                        120,
                        pose=(1.5 * np.cos(index), 1.5 * np.sin(index), 1.8) + identity[3:],
                        metadata_pose=identity,
                        distance_m=15.0 + index,
                    )
                    for index, (lidar_id, model) in enumerate(NUPLAN_LIDAR_MODELS.items())
                ),
            ),
        ),
        DatasetCase(
            "nureasoning",
            (
                tuple(
                    SyntheticLidar(
                        lidar_id,
                        model,
                        ring + (RANGE, RETURN_INDEX),
                        128,
                        30,
                        pose=(1.5 * np.cos(index), 1.5 * np.sin(index), 1.5) + identity[3:],
                        metadata_pose=identity,
                        distance_m=15.0 + index,
                    )
                    for index, (lidar_id, model) in enumerate(NUREASONING_LIDAR_MODELS.items())
                ),
            ),
        ),
        DatasetCase(
            "nuscenes",
            (
                (
                    SyntheticLidar(
                        top, NUSCENES_LIDAR_MODEL, ring, 32, 200, pose=(0.94, 0.0, 1.84) + identity[3:], dropout=0.0
                    ),
                ),
            ),
        ),
        DatasetCase(
            "once",
            ((SyntheticLidar(top, ONCE_LIDAR_MERGED_METADATA[top].lidar_model, basic, 40, 120, pose=identity),),),
        ),
        DatasetCase(
            "pandaset",
            (
                (
                    SyntheticLidar(top, pandaset[top], (IDS, INTENSITY, TIMESTAMPS), 64, 80, pose=pandaset_top_pose),
                    SyntheticLidar(
                        LidarID.LIDAR_FRONT,
                        pandaset[LidarID.LIDAR_FRONT],
                        (IDS, INTENSITY, TIMESTAMPS),
                        50,
                        80,
                        pose=pandaset_front_pose,
                        elevations_deg=(10.0, -15.0),
                    ),
                ),
            ),
        ),
        DatasetCase(
            "physical-ai-av", ((SyntheticLidar(top, hyperion, (INTENSITY, TIMESTAMPS, CHANNEL, COLUMN), 128, 50),),)
        ),
        DatasetCase(
            "roadwork4d",
            (
                (
                    SyntheticLidar(
                        LidarID.LIDAR_FRONT,
                        LidarModel("pseudo lidar from camera depth", LidarScanPattern.UNKNOWN),
                        (),
                        40,
                        80,
                        pose=identity,
                        elevations_deg=(10.0, -20.0),
                    ),
                ),
            ),
            merged=False,
        ),
        DatasetCase(
            "truckdrive",
            (
                (
                    SyntheticLidar(
                        AEVA_LIDAR_ID,
                        AEVA_LIDAR_MODEL,
                        (IDS, INTENSITY, TIMESTAMPS, SENSOR, RADIAL_VELOCITY, REFLECTIVITY),
                        60,
                        70,
                        pose=(4.0, 0.0, 2.5) + identity[3:],
                        elevations_deg=(10.0, -15.0),
                        sensors_to_imu_se3={k: PoseSE3(4.0, 0.2 * k, 2.5, 1.0, 0.0, 0.0, 0.0) for k in (1, 2, 3, 6, 7)},
                    ),
                ),
                (
                    SyntheticLidar(
                        OUSTER_LIDAR_ID_MAPPING["sideward_left"],
                        OUSTER_LIDAR_MODELS["sideward_left"],
                        timed,
                        128,
                        40,
                        pose=(3.0, 1.3, 1.5) + identity[3:],
                        elevations_deg=(45.0, -45.0),
                        distance_m=16.0,
                    ),
                ),
            ),
            merged=False,
        ),
        DatasetCase(
            "wod-perception",
            (
                tuple(
                    SyntheticLidar(
                        lidar_id,
                        LidarModel("Waymo lidar", LidarScanPattern.SPINNING, num_lasers=num_lasers),
                        (RANGE, INTENSITY, ELONGATION, IDS, CHANNEL, COLUMN),
                        num_lasers,
                        firings,
                        pose=pose,
                        elevations_deg=elevations,
                    )
                    for lidar_id, num_lasers, firings, pose, elevations in (
                        (top, 64, 150, (1.43, 0.0, 2.18) + identity[3:], (2.4, -17.6)),
                        (LidarID.LIDAR_FRONT, 200, 30, (4.07, 0.0, 0.69) + identity[3:], (30.0, -60.0)),
                        (LidarID.LIDAR_SIDE_LEFT, 200, 30, (3.25, 1.03, 0.98) + identity[3:], (30.0, -60.0)),
                        (LidarID.LIDAR_SIDE_RIGHT, 200, 30, (3.25, -1.03, 0.98) + identity[3:], (30.0, -60.0)),
                        (LidarID.LIDAR_BACK, 200, 30, (-1.15, 0.0, 0.46) + identity[3:], (30.0, -60.0)),
                    )
                ),
            ),
        ),
        DatasetCase(
            "zod",
            (
                tuple(
                    SyntheticLidar(
                        lidar_id,
                        ZOD_LIDAR_MODELS[lidar_id],
                        timed,
                        ZOD_LIDAR_MODELS[lidar_id].num_lasers,
                        firings,
                        pose=pose,
                        elevations_deg=elevations,
                    )
                    for lidar_id, firings, pose, elevations in (
                        (top, 60, (1.5, 0.0, 1.9) + identity[3:], (15.0, -25.0)),
                        (LidarID.LIDAR_SIDE_RIGHT, 250, (2.0, -0.9, 1.0) + identity[3:], (15.0, -15.0)),
                        (LidarID.LIDAR_SIDE_LEFT, 250, (2.0, 0.9, 1.0) + identity[3:], (15.0, -15.0)),
                    )
                ),
            ),
        ),
    ]


CASES = _cases()


def _write_and_read(tmp_path: Path, dataset: str, metadata, xyz, features, **writer_kwargs):
    """Write one sweep with the lidar writer and read it back.

    :return: The lidar that the reader gives, the blob and the codec description of the file (or None).
    """
    from py123d.api.scene.arrow.modalities.arrow_lidar import ArrowLidarReader, ArrowLidarWriter

    tmp_path.mkdir(parents=True, exist_ok=True)
    writer = ArrowLidarWriter(
        log_dir=tmp_path,
        metadata=metadata,
        log_metadata=LogMetadata(dataset=dataset, split=f"{dataset}_test", log_name="log_001", location=None),
        lidar_store_option="binary",
        **writer_kwargs,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # Spindle says when it fits a configuration on a sweep.
        writer.write_modality(
            Lidar(
                timestamp=Timestamp.from_us(T0_US),
                timestamp_end=Timestamp.from_us(T0_US + SWEEP_US),
                metadata=metadata,
                point_cloud_3d=xyz,
                point_cloud_features=features,
            )
        )
    writer.close()
    table = pa.ipc.open_file(str(tmp_path / f"{metadata.modality_key}.arrow")).read_all()
    lidar = ArrowLidarReader.read_at_index(0, table, metadata, dataset)
    blob = table[f"{metadata.modality_key}.data"][0].as_py()
    description = None
    if table.schema.metadata and CODEC_METADATA_KEY in table.schema.metadata:
        description = decode_codec_metadata(table.schema.metadata[CODEC_METADATA_KEY])
    return lidar, blob, description


def _codec_of_every_lidar(blob: bytes, lidar_ids: List[int]) -> Dict[int, str]:
    """The codec that holds the points of every lidar of a blob."""
    if not is_per_lidar_binary(blob):
        return {lidar_id: detect_point_cloud_codec(blob).name for lidar_id in lidar_ids}
    head = msgpack.unpackb(bytes(blob[5:]), raw=False)
    return {lidar_id: part["codec"] for part in head["parts"] for lidar_id in part["ids"]}


def _matched_rows(xyz: npt.NDArray, decoded: npt.NDArray) -> npt.NDArray[np.int64]:
    """The row of every decoded point of a codec that does not keep the order: its nearest point, one to one."""
    distance, rows = cKDTree(xyz.astype(np.float64)).query(decoded.astype(np.float64))
    assert len(np.unique(rows)) == len(rows), "The decoded points do not match the rows one to one."
    assert distance.max(initial=0.0) <= BOUND + 1e-6
    return rows


def _check_roundtrip(case: DatasetCase, xyz, features, lidar: Lidar, codecs: Dict[int, str], poses) -> None:
    """Every point within the bound, every feature with its dtype, the rows in order where Spindle keeps it."""
    decoded_xyz = lidar.point_cloud_3d
    decoded = lidar.point_cloud_features or {}
    assert decoded_xyz.shape == xyz.shape and decoded_xyz.dtype == np.float32
    assert set(decoded) == set(features)
    for key, values in features.items():
        assert decoded[key].dtype == values.dtype, key
    ids, decoded_ids = features.get(IDS.serialize()), decoded.get(IDS.serialize())
    for lidar_id, codec in codecs.items():
        # The rows of the lidar in the input, and in the decoded sweep (kedec gives the points lidar by lidar).
        rows = np.flatnonzero(ids == lidar_id) if ids is not None else np.arange(len(xyz))
        out = np.flatnonzero(decoded_ids == lidar_id) if ids is not None else np.arange(len(xyz))
        assert len(out) == len(rows)
        if codec == "spindle" and case.dataset not in SPINDLE_REORDERS:
            source = rows  # Spindle keeps the order of the rows.
        elif codec == "spindle":
            from spindle_lidar.py123d_codec import pose_matrix, spindle_order

            part = {key: values[rows] for key, values in features.items()}
            matrices = {key: pose_matrix(pose) for key, pose in poses.items()}
            source = rows[spindle_order(xyz[rows], part, matrices, case.dataset)]
        else:
            source = rows[_matched_rows(xyz[rows], decoded_xyz[out])]
        error = np.linalg.norm(decoded_xyz[out].astype(np.float64) - xyz[source], axis=1)
        assert error.max(initial=0.0) <= BOUND + 1e-6, f"{codec}: lidar {LidarID(lidar_id).name} off by {error.max()}"
        for key, values in features.items():
            got, expected = decoded[key][out], values[source]
            if codec != "spindle":
                np.testing.assert_array_equal(got, expected, err_msg=f"{codec}: {key}")  # kedec keeps every feature.
            elif key == INTENSITY.serialize():
                assert spearmanr(got, expected).statistic > 0.98  # Spindle keeps the ranks of the intensity.
            elif key == TIMESTAMPS.serialize():
                assert np.abs(got.astype(np.int64) - expected).max(initial=0) <= 1
            elif key == RANGE.serialize():
                np.testing.assert_allclose(got, expected, atol=BOUND + 1e-6, rtol=0, err_msg=key)
            elif key == ELONGATION.serialize():
                np.testing.assert_allclose(got, expected, atol=1e-6, rtol=0, err_msg=key)
            else:
                np.testing.assert_array_equal(got, expected, err_msg=f"{codec}: {key}")


def _file_metadata(case: DatasetCase, lidars: Tuple[SyntheticLidar, ...]):
    if case.merged:
        return LidarMergedMetadata({lidar.lidar_id: lidar.metadata() for lidar in lidars})
    assert len(lidars) == 1
    return lidars[0].metadata()


@pytest.fixture(scope="module")
def spindle_preset() -> Dict[str, object]:
    """The lidar settings of the preset codec=spindle, as the log writer passes them to the lidar writer."""
    import hydra
    from hydra import compose, initialize_config_module

    with initialize_config_module(config_module="py123d.script.config.conversion", version_base=None):
        cfg = compose(config_name="default_conversion", overrides=["dataset=nuplan-mini", "codec=spindle"])
    config = hydra.utils.instantiate(cfg.dataset.log_writer_config)
    return {
        "lidar_codec": config.lidar_codec,
        "lidar_codec_config": config.lidar_codec_config,
        "lidar_codec_spinning": config.lidar_codec_spinning,
        "lidar_codecs": config.lidar_codecs,
        "lidar_codec_nonspinning": config.lidar_codec_nonspinning,
    }


def test_spindle_preset(spindle_preset):
    assert spindle_preset["lidar_codec"] == "kedec"
    assert spindle_preset["lidar_codec_spinning"] == "spindle"
    assert spindle_preset["lidar_codec_nonspinning"] == SMALLEST
    assert spindle_preset["lidar_codecs"] == {}
    assert spindle_preset["lidar_codec_config"].spindle_bound_m == BOUND
    assert spindle_preset["lidar_codec_config"].spindle_dataset == ""  # The lidar writer sets the dataset of the log.


@pytest.mark.parametrize("case", CASES, ids=str)
def test_kedec_roundtrip(case: DatasetCase, tmp_path: Path):
    for index, lidars in enumerate(case.files):
        xyz, features = _merged_sweep(lidars, seed=index)
        metadata = _file_metadata(case, lidars)
        lidar, blob, description = _write_and_read(
            tmp_path / str(index), case.dataset, metadata, xyz, features, lidar_codec="kedec"
        )
        assert detect_point_cloud_codec(blob).name == "kedec" and description["codec"] == "kedec"
        codecs = {int(item.lidar_id): "kedec" for item in lidars}
        _check_roundtrip(case, xyz, features, lidar, codecs, {})


@pytest.mark.parametrize("case", CASES, ids=str)
def test_spindle_preset_roundtrip(case: DatasetCase, tmp_path: Path, spindle_preset):
    pytest.importorskip("spindle_lidar")
    for index, lidars in enumerate(case.files):
        xyz, features = _merged_sweep(lidars, seed=index)
        metadata = _file_metadata(case, lidars)
        lidar, blob, description = _write_and_read(
            tmp_path / str(index), case.dataset, metadata, xyz, features, **spindle_preset
        )
        expected = {item.lidar_id.name: "spindle" if item.spinning else SMALLEST for item in lidars}
        codecs = _codec_of_every_lidar(blob, [int(item.lidar_id) for item in lidars])
        for item in lidars:
            # A spinning lidar uses Spindle, the others the smaller blob of kedec and Spindle.
            assert codecs[int(item.lidar_id)] in (("spindle",) if item.spinning else ("spindle", "kedec"))
        if set(expected.values()) == {"spindle"}:
            assert description["codec"] == "spindle"  # One codec: the file stores plain blobs of Spindle.
        else:
            assert description["codec"] == "per_lidar" and description["lidar_codecs"] == expected
        assert _spindle_dataset_of(description) == case.dataset
        poses = {int(item.lidar_id): list(item.metadata_pose or item.pose) for item in lidars}
        _check_roundtrip(case, xyz, features, lidar, codecs, poses)


def _spindle_dataset_of(description: dict) -> str:
    """The dataset whose Spindle configurations the file uses (set by the lidar writer)."""
    options = description["codecs"]["spindle"]["options"] if "codecs" in description else description["options"]
    return options["spindle_dataset"]
