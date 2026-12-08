"""Parser of the Zenseact Open Dataset (ZOD): Frames, Sequences and Drives, one 123D log per frame, sequence or drive."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union

import numpy as np

from py123d.datatypes import (
    BoxDetectionAttributes,
    BoxDetectionSE3,
    BoxDetectionsSE3,
    Camera,
    EgoStateSE3,
    KannalaBrandtCameraMetadata,
    LogMetadata,
    SegmentationCameraMetadata,
    Timestamp,
)
from py123d.datatypes.modalities.base_modality import BaseModality
from py123d.datatypes.sensors.radar import RadarMergedMetadata
from py123d.geometry import BoundingBoxSE3, PoseSE3
from py123d.parser.base_dataset_parser import (
    BaseDatasetParser,
    BaseLogParser,
    BaseMapParser,
    ModalitiesSync,
    ParsedCamera,
    ParsedLidar,
    ParsedRadar,
)
from py123d.parser.camera_segmentation_registry import ZodCameraSegmentationLabel
from py123d.parser.physical_ai_av.utils.physical_ai_av_helper import find_closest_index
from py123d.parser.zod.utils.zod_annotations import rasterize_zod_image_annotations, zod_box_detections_2d, zod_scene
from py123d.parser.zod.utils.zod_constants import (
    ZOD_BOX_DETECTIONS_SE3_METADATA,
    ZOD_CAMERA_DIR,
    ZOD_DATASET_NAME,
    ZOD_EGO_STATE_SE3_METADATA,
    ZOD_MAX_POSE_EXTRAPOLATION_US,
    ZOD_RADAR_ID,
    ZOD_SPLITS,
    ZOD_SYNC_MAX_OFFSET_US,
    ZOD_TRAINVAL_FILE,
)
from py123d.parser.zod.utils.zod_utils import (
    ZodEgoMotion,
    read_json,
    zod_camera_metadata,
    zod_lidar_merged_metadata,
    zod_lidar_to_ego_matrix,
    zod_objects_to_boxes,
    zod_radar_metadata,
    zod_scan_time_us,
    zod_time_to_us,
)
from py123d.parser.zod.utils.zod_vehicle_data import (
    VEHICLE_GROUP_MODALITY_IDS,
    oxts_gnss_samples,
    oxts_imu_samples,
    read_zod_oxts,
    read_zod_vehicle_data,
    satellite_gnss_samples,
    vehicle_signal_samples,
)
from py123d.parser.zod.zod_sensor_io import zod_radar_scan_times_us

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ZodLogEntry:
    """The paths (relative to the data root) and the keyframe time of one ZOD frame, sequence or drive."""

    log_id: str
    split: str
    keyframe_time_us: int
    calibration_path: str
    ego_motion_path: str
    lidar_dir: str
    lidar_is_compensated: Dict[str, bool]  # the is_compensated flag of each scan, by file name
    camera_dir: str
    annotation_paths: Dict[str, str]
    metadata_path: Optional[str]
    oxts_path: Optional[str]
    vehicle_data_path: Optional[str]
    radar_paths: Tuple[str, ...]


class ZodParser(BaseDatasetParser):
    """Dataset parser for the Zenseact Open Dataset (ZOD): Frames, Sequences and Drives.

    Each frame, sequence or drive becomes one log, with one row per lidar scan: the scan as a merged sweep of the
    VLS-128 and the two VLP-16, motion compensated into the reference frame at one time, and the ego state at that
    time. The front camera, the front radar (Sequences and Drives), and where present the OxTS GNSS/IMU
    (``oxts.hdf5``) and the vehicle signals (``vehicle_data.hdf5``, read with h5py: ``pip install py123d[zod]``), are
    streams at their own times. The annotations of the keyframe (3D and 2D boxes, the label map and ``zod_scene``) are
    attached to the keyframe scan.
    """

    def __init__(
        self,
        splits: List[str],
        zod_data_root: Union[Path, str],
        log_names: Optional[List[str]] = None,
    ) -> None:
        """Initializes the :class:`ZodParser`.

        :param splits: Splits to convert, e.g. ``zod_train`` (Frames), ``zod-sequences-mini_val``; see ``ZOD_SPLITS``.
        :param zod_data_root: Root of the ZOD download, holding ``trainval-<subset>-<version>.json`` and the folders
            ``single_frames/``, ``sequences/`` and ``drives/``.
        :param log_names: Optional ids of frames, sequences or drives to convert; None converts all of the splits.
        """
        for split in splits:
            assert split in ZOD_SPLITS, f"Split {split} is not available. Available splits: {list(ZOD_SPLITS)}"
        self._splits = list(splits)
        self._zod_data_root = Path(zod_data_root)
        self._log_names = set(log_names) if log_names is not None else None
        self._log_entries = self._collect_log_entries()

    def _collect_log_entries(self) -> List[ZodLogEntry]:
        """Reads the entries of the splits from ``trainval-<subset>-<version>.json``, without the blacklisted ones and
        those whose folder lacks the calibration, the ego motion or the lidar scans."""
        entries: List[ZodLogEntry] = []
        num_missing = 0
        trainval_files: Dict[Tuple[str, str], Dict] = {}
        for split in self._splits:
            subset, version, key = ZOD_SPLITS[split]
            if (subset, version) not in trainval_files:
                trainval_path = self._zod_data_root / ZOD_TRAINVAL_FILE.format(subset=subset, version=version)
                assert trainval_path.exists(), f"ZOD {subset} list {trainval_path} does not exist."
                trainval_files[(subset, version)] = read_json(trainval_path)
            trainval = trainval_files[(subset, version)]
            blacklisted = {info["id"] for info in trainval.get("blacklisted", [])}
            for info in trainval[key]:
                if info["id"] in blacklisted or (self._log_names is not None and info["id"] not in self._log_names):
                    continue
                entry = _log_entry_from_info(info, split)
                if all(
                    (self._zod_data_root / path).exists()
                    for path in (entry.calibration_path, entry.ego_motion_path, entry.lidar_dir)
                ):
                    entries.append(entry)
                else:
                    num_missing += 1
        if num_missing > 0:
            logger.warning(f"Skipping {num_missing} ZOD entries without calibration, ego motion or lidar scans.")
        return entries

    def get_log_parsers(self) -> List[ZodLogParser]:  # type: ignore
        """Inherited, see superclass."""
        return [ZodLogParser(self._zod_data_root, entry) for entry in self._log_entries]

    def get_map_parsers(self) -> List[BaseMapParser]:
        """Inherited, see superclass."""
        return []  # ZOD has no maps.


class ZodLogParser(BaseLogParser):
    """Lightweight, picklable handle to one ZOD frame, sequence or drive."""

    def __init__(self, zod_data_root: Path, entry: ZodLogEntry) -> None:
        self._zod_data_root = Path(zod_data_root)
        self._entry = entry

    def get_log_metadata(self) -> LogMetadata:
        """Inherited, see superclass."""
        return LogMetadata(
            dataset=ZOD_DATASET_NAME, split=self._entry.split, log_name=self._entry.log_id, location=None
        )

    def iter_modalities_sync(self) -> Iterator[ModalitiesSync]:
        """Inherited, see superclass: one row per lidar scan with the sample of every stream nearest to it within
        ``ZOD_SYNC_MAX_OFFSET_US``."""
        sweep_times_us, ego_states, lidars, streams, keyframe_index, keyframe_modalities = self._read()
        stream_times_us = [np.array([m.timestamp.time_us for m in stream], dtype=np.int64) for stream in streams]
        for index, time_us in enumerate(sweep_times_us):
            modalities: List[BaseModality] = [ego_states[index], lidars[index]]
            for stream, times_us in zip(streams, stream_times_us):
                nearest = find_closest_index(times_us, int(time_us))
                if abs(int(times_us[nearest]) - int(time_us)) <= ZOD_SYNC_MAX_OFFSET_US:
                    modalities.append(stream[nearest])
            if index == keyframe_index:
                modalities.extend(keyframe_modalities)
            yield ModalitiesSync(timestamp=Timestamp.from_us(int(time_us)), modalities=modalities)

    def iter_modalities_async(self) -> Iterator[BaseModality]:
        """Inherited, see superclass: every sample of every stream at its own time (e.g. the images at 10.1 Hz, the
        lidar at about 9 Hz)."""
        _, ego_states, lidars, streams, _, keyframe_modalities = self._read()
        yield from ego_states
        yield from lidars
        for stream in streams:
            yield from stream
        yield from keyframe_modalities

    def _read(
        self,
    ) -> Tuple[np.ndarray, List[EgoStateSE3], List[ParsedLidar], List[List[BaseModality]], int, List[BaseModality]]:
        """The sweep times, ego states, sweeps, the other streams (each non-empty and in time order), the keyframe
        scan index and the modalities of the keyframe.

        Every scan in the folder is a sweep. The keyframe scan (nearest to ``keyframe_time``, as the devkit's
        ``Information.get_key_lidar_frame``) is compensated to ``keyframe_time`` (the camera time, at which the boxes
        are annotated), every other scan to its file-name time plus the same offset (about 28 ms, when the VLS-128
        faces forward).
        """
        entry, root = self._entry, self._zod_data_root
        ego_motion = ZodEgoMotion.from_json(root / entry.ego_motion_path)
        calibration = read_json(root / entry.calibration_path)
        lidar_to_ego = zod_lidar_to_ego_matrix(calibration)
        lidar_metadata = zod_lidar_merged_metadata(lidar_to_ego)

        scan_paths = sorted((root / entry.lidar_dir).glob("*.npy"), key=zod_scan_time_us)
        assert len(scan_paths) > 0, f"No lidar scans in {root / entry.lidar_dir}."
        scan_times_us = np.array([zod_scan_time_us(path) for path in scan_paths], dtype=np.int64)
        keyframe_index = int(np.argmin(np.abs(scan_times_us - entry.keyframe_time_us)))
        sweep_times_us = scan_times_us + (entry.keyframe_time_us - scan_times_us[keyframe_index])

        ego_states, lidars = [], []
        for scan_path, scan_time_us, sweep_time_us in zip(scan_paths, scan_times_us, sweep_times_us):
            ego_states.append(
                EgoStateSE3.from_imu(
                    imu_se3=PoseSE3.from_transformation_matrix(ego_motion.pose_at(int(sweep_time_us))),
                    metadata=ZOD_EGO_STATE_SE3_METADATA,
                    timestamp=Timestamp.from_us(int(sweep_time_us)),
                )
            )
            assert scan_path.name in entry.lidar_is_compensated, f"{scan_path.name} is not among the info's scans."
            # The points of a scan are stored in time order: the first and last give the sweep window.
            relative_times_us = np.load(scan_path, mmap_mode="r")["timestamp"]
            lidars.append(
                ParsedLidar(
                    metadata=lidar_metadata,
                    start_timestamp=Timestamp.from_us(int(scan_time_us) + int(relative_times_us[0])),
                    end_timestamp=Timestamp.from_us(int(scan_time_us) + int(relative_times_us[-1])),
                    dataset_root=root,
                    relative_path=str(scan_path.relative_to(root)),
                    load_kwargs={
                        "target_timestamp_us": int(sweep_time_us),
                        "is_compensated": entry.lidar_is_compensated[scan_path.name],
                        "ego_motion_path": entry.ego_motion_path,
                        "calibration_path": entry.calibration_path,
                    },
                )
            )

        cameras = []
        camera_metadata = zod_camera_metadata(calibration)
        first_us = int(ego_motion.timestamps_us[0]) - ZOD_MAX_POSE_EXTRAPOLATION_US
        last_us = int(ego_motion.timestamps_us[-1]) + ZOD_MAX_POSE_EXTRAPOLATION_US
        if (root / entry.camera_dir).is_dir():  # the images are optional in the devkit's download
            for image_path in sorted((root / entry.camera_dir).glob("*.jpg"), key=zod_scan_time_us):
                time_us = zod_scan_time_us(image_path)
                if first_us <= time_us <= last_us:
                    ego_to_global = ego_motion.pose_at(time_us)
                    camera_to_ego = camera_metadata.camera_to_imu_se3.transformation_matrix
                    cameras.append(
                        ParsedCamera(
                            metadata=camera_metadata,
                            timestamp=Timestamp.from_us(time_us),
                            camera_to_global_se3=PoseSE3.from_transformation_matrix(ego_to_global @ camera_to_ego),
                            dataset_root=root,
                            relative_path=image_path.relative_to(root),
                        )
                    )

        radars = _read_radars(root, entry, calibration, first_us, last_us)
        vehicle_streams = _read_vehicle_streams(root, entry, first_us, last_us)
        streams = [stream for stream in [cameras, radars, *vehicle_streams] if stream]
        keyframe_modalities = _keyframe_modalities(root, entry, lidar_to_ego, ego_motion, camera_metadata)
        return sweep_times_us, ego_states, lidars, streams, keyframe_index, keyframe_modalities


def _keyframe_modalities(
    root: Path,
    entry: ZodLogEntry,
    lidar_to_ego: np.ndarray,
    ego_motion: ZodEgoMotion,
    camera_metadata: KannalaBrandtCameraMetadata,
) -> List[BaseModality]:
    """The annotations of the keyframe (the time of its image), as far as annotated: the 3D boxes, the 2D boxes of the
    objects and traffic signs, the ego road and lane markings as a label map of the front camera, and the scene tags
    with the raw polygons and polylines (custom modality ``zod_scene``)."""

    def read_optional(path: Optional[str]) -> Optional[Any]:
        return read_json(root / path) if path is not None and (root / path).exists() else None

    def read_annotation(project: str) -> Optional[Any]:
        return read_optional(entry.annotation_paths.get(project))

    keyframe_us = entry.keyframe_time_us
    ego_road, lane_markings = read_annotation("ego_road"), read_annotation("lane_markings")
    ego_to_global = ego_motion.pose_at(keyframe_us)
    modalities: List[BaseModality] = []
    objects = read_annotation("object_detection")
    if objects is not None:
        boxes, labels, tokens = zod_objects_to_boxes(objects, lidar_to_ego, ego_to_global)
        modalities.append(
            BoxDetectionsSE3(
                box_detections=[
                    BoxDetectionSE3(
                        attributes=BoxDetectionAttributes(label=label, track_token=token),
                        bounding_box_se3=BoundingBoxSE3.from_array(box),
                    )
                    for box, label, token in zip(boxes, labels, tokens)
                ],
                timestamp=Timestamp.from_us(keyframe_us),
                metadata=ZOD_BOX_DETECTIONS_SE3_METADATA,
            )
        )
    box_detections_2d = zod_box_detections_2d(objects, read_annotation("traffic_signs"), Timestamp.from_us(keyframe_us))
    if box_detections_2d is not None:
        modalities.append(box_detections_2d)
    label_map = rasterize_zod_image_annotations(ego_road, lane_markings, camera_metadata.width, camera_metadata.height)
    if label_map is not None:  # drawn from the annotations alone, so also written without the images
        camera_to_ego = camera_metadata.camera_to_imu_se3.transformation_matrix
        modalities.append(
            Camera(
                metadata=SegmentationCameraMetadata(
                    camera_metadata=camera_metadata, segmentation_label_class=ZodCameraSegmentationLabel
                ),
                image=label_map,
                camera_to_global_se3=PoseSE3.from_transformation_matrix(ego_to_global @ camera_to_ego),
                timestamp=Timestamp.from_us(keyframe_us),
            )
        )
    scene = zod_scene(
        read_optional(entry.metadata_path),
        read_annotation("road_condition"),
        ego_road,
        lane_markings,
        Timestamp.from_us(keyframe_us),
    )
    if scene is not None:
        modalities.append(scene)
    return modalities


def _read_radars(
    root: Path, entry: ZodLogEntry, calibration: Dict[str, Any], start_us: int, end_us: int
) -> List[BaseModality]:
    """The scans of the front radar within [start_us, end_us], one per scan at its own time (about 16 Hz): the radar
    file covers about one second more than the ego poses on either side."""
    radar_metadata = zod_radar_metadata(calibration)
    if radar_metadata is None:
        return []
    merged_metadata = RadarMergedMetadata({ZOD_RADAR_ID: radar_metadata})
    radars: List[BaseModality] = []
    for radar_path in entry.radar_paths:
        if not (root / radar_path).exists():
            continue
        for scan_index, time_us in sorted(zod_radar_scan_times_us(root / radar_path).items(), key=lambda item: item[1]):
            if start_us <= time_us <= end_us:
                radars.append(
                    ParsedRadar(
                        metadata=merged_metadata,
                        timestamp=Timestamp.from_us(time_us),
                        dataset_root=root,
                        relative_path=radar_path,
                        iteration=scan_index,
                        load_kwargs={"scan_index": scan_index},
                    )
                )
    return radars


def _read_vehicle_streams(root: Path, entry: ZodLogEntry, start_us: int, end_us: int) -> List[List[BaseModality]]:
    """The OxTS IMU and GNSS samples (``oxts.hdf5``) and the vehicle signals and satellite fixes
    (``vehicle_data.hdf5``) within [start_us, end_us]: the files cover more than the log (the OxTS from 5 s before
    to 25 s after a sequence, the vehicle data about an hour around it)."""
    has_oxts = entry.oxts_path is not None and (root / entry.oxts_path).exists()
    has_vehicle_data = entry.vehicle_data_path is not None and (root / entry.vehicle_data_path).exists()
    streams: List[List[BaseModality]] = []
    if has_oxts:
        oxts = read_zod_oxts(root / entry.oxts_path).clipped(start_us, end_us)  # type: ignore[operator]
        origin = read_json(root / entry.ego_motion_path).get("origin_lat_lon")
        streams += [oxts_imu_samples(oxts), oxts_gnss_samples(oxts, origin)]  # type: ignore[list-item]
    if has_vehicle_data:
        groups = read_zod_vehicle_data(root / entry.vehicle_data_path)  # type: ignore[operator]
        groups = {group: series.clipped(start_us, end_us) for group, series in groups.items()}
        for group, modality_id in VEHICLE_GROUP_MODALITY_IDS.items():
            if group in groups:
                streams.append(vehicle_signal_samples(groups[group], modality_id))  # type: ignore[arg-type]
        if "satellite" in groups:
            streams.append(satellite_gnss_samples(groups["satellite"]))  # type: ignore[arg-type]
    return streams


def _log_entry_from_info(info: Dict, split: str) -> ZodLogEntry:
    """The :class:`ZodLogEntry` of one entry of ``trainval-<subset>-<version>.json`` (the devkit's ``Information``)."""
    entry_dir = Path(info["calibration_path"]).parent
    return ZodLogEntry(
        log_id=info["id"],
        split=split,
        keyframe_time_us=zod_time_to_us(info["keyframe_time"]),
        calibration_path=str(info["calibration_path"]),
        ego_motion_path=str(info["ego_motion_path"]),
        lidar_dir=str(entry_dir / "lidar_velodyne"),
        lidar_is_compensated={
            Path(frame["filepath"]).name: bool(frame["is_compensated"])
            for frame in (info.get("lidar_frames") or {}).get("velodyne", [])
        },
        camera_dir=str(entry_dir / ZOD_CAMERA_DIR),
        annotation_paths={
            project: str(annotation["filepath"]) for project, annotation in (info.get("annotations") or {}).items()
        },
        metadata_path=info.get("metadata_path"),
        oxts_path=info.get("oxts_path"),
        vehicle_data_path=info.get("vehicle_data_path"),
        radar_paths=tuple(str(frame["filepath"]) for frame in (info.get("radar_frames") or {}).get("front", [])),
    )
