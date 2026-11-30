"""Parser of the Zenseact Open Dataset (ZOD): Frames, Sequences and Drives, one 123D log per frame, sequence or drive."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np

from py123d.datatypes import (
    BoxDetectionAttributes,
    BoxDetectionSE3,
    BoxDetectionsSE3,
    Camera,
    CustomModality,
    CustomModalityMetadata,
    EgoStateSE3,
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
from py123d.parser.zod.utils.zod_annotations import rasterize_zod_image_annotations, zod_annotation_record
from py123d.parser.zod.utils.zod_constants import (
    ZOD_ANNOTATIONS_MODALITY_ID,
    ZOD_BLACKLISTED_KEY,
    ZOD_BOX_DETECTIONS_SE3_METADATA,
    ZOD_CAMERA_ANONYMIZATIONS,
    ZOD_DATASET_NAME,
    ZOD_DYNAMICS_HALF_WINDOW_US,
    ZOD_EGO_STATE_SE3_METADATA,
    ZOD_FRAMES,
    ZOD_MAX_EGO_SIDESLIP_DEG,
    ZOD_MAX_POSE_EXTRAPOLATION_US,
    ZOD_MIN_SPEED_FOR_SIDESLIP_MPS,
    ZOD_RADAR_ID,
    ZOD_SPLIT_SUBSETS,
    ZOD_SPLITS,
    ZOD_TRAINVAL_FILE,
    ZOD_VERSIONS,
)
from py123d.parser.zod.utils.zod_utils import (
    ZodEgoMotion,
    nearest_assignment,
    read_json,
    zod_camera_metadata,
    zod_lidar_merged_metadata,
    zod_lidar_to_ego_matrix,
    zod_objects_to_boxes,
    zod_radar_metadata,
    zod_scan_time_us,
    zod_time_to_us,
)

logger = logging.getLogger(__name__)

# A synchronized row takes the sample of another stream nearest to its time within half that stream's period; a stream
# with a single sample (the keyframe image of a frame) within half a lidar period.
_SINGLE_SAMPLE_TOLERANCE_US = 55_000


@dataclass(frozen=True)
class ZodLogEntry:
    """The paths (relative to the data root) and times of one ZOD frame, sequence or drive."""

    subset: str
    log_id: str
    split: str
    keyframe_time_us: int
    calibration_path: str
    ego_motion_path: str
    lidar_dir: str
    metadata_path: Optional[str] = None
    oxts_path: Optional[str] = None
    vehicle_data_path: Optional[str] = None
    annotation_paths: Tuple[Tuple[str, str], ...] = field(default_factory=tuple)
    camera_dirs: Tuple[Tuple[str, str], ...] = field(default_factory=tuple)
    radar_paths: Tuple[str, ...] = field(default_factory=tuple)


class ZodParser(BaseDatasetParser):
    """Dataset parser for the Zenseact Open Dataset (ZOD): Frames, Sequences and Drives.

    Each frame, sequence or drive becomes one log. The subset is chosen by the split names (``zod_*`` for Frames,
    ``zod-sequences_*`` and ``zod-drives_*``), their entries come from ``trainval-<subset>-<version>.json``.

    - Lidar: one merged sweep (VLS-128 and two VLP-16) per scan, motion compensated into the reference frame at one
      time per sweep. Frames: the scans up to the keyframe scan (optionally the ones after it); Sequences and Drives:
      all scans.
    - Ego states at the sweep times, the front camera (Kannala-Brandt), the front radar (Sequences and Drives), the
      OxTS GNSS/IMU and the vehicle signals where present.
    - At the keyframe: the 3D boxes, a semantic label map of the ego road and lane markings, and a record of the other
      annotations (custom modality ``zod_annotations``).
    """

    def __init__(
        self,
        splits: List[str],
        zod_data_root: Union[Path, str],
        version: str = "full",
        log_names: Optional[List[str]] = None,
        include_scans_after_keyframe: bool = False,
        remove_ego_returns: bool = True,
        camera_anonymization: Optional[str] = "blur",
        camera_annotation_maps: bool = True,
        include_annotation_record: bool = True,
        include_radar: bool = True,
        include_vehicle_data: bool = True,
    ) -> None:
        """Initializes the :class:`ZodParser`.

        :param splits: Splits to convert: ``zod_train``, ``zod_val`` (Frames), ``zod-sequences_train``,
            ``zod-sequences_val``, ``zod-drives_train``, ``zod-drives_val``.
        :param zod_data_root: Root of the ZOD download, holding ``trainval-<subset>-<version>.json`` and the folders
            ``single_frames/``, ``sequences/`` and ``drives/``.
        :param version: ``'full'`` or ``'mini'``.
        :param log_names: Optional ids of frames, sequences or drives to convert; None converts all of the splits.
        :param include_scans_after_keyframe: Frames only: also converts the scans after the keyframe present in the
            frame folder (the mini version has 10 of them, the full version none).
        :param remove_ego_returns: Drops the lidar points that hit the ego vehicle (inside the devkit's box).
        :param camera_anonymization: ``'blur'`` (default) or ``'dnat'``: the images of ``camera_front_<value>``; None
            converts no images. A missing folder means no camera.
        :param camera_annotation_maps: Writes the ego road and lane markings of the keyframe as a semantic label map
            of the front camera. The label map is created in memory and needs a camera store option other than
            ``'path'``.
        :param include_annotation_record: Writes the other annotations of the keyframe as the custom modality
            ``zod_annotations``.
        :param include_radar: Converts the front radar (Sequences and Drives).
        :param include_vehicle_data: Converts the OxTS GNSS/IMU (``oxts.hdf5``) and the vehicle signals
            (``vehicle_data.hdf5``) where present; needs h5py (``pip install py123d[zod]``).
        """
        for split in splits:
            assert split in ZOD_SPLITS, f"Split {split} is not available. Available splits: {ZOD_SPLITS}"
        assert version in ZOD_VERSIONS, f"Version {version} is not available. Available versions: {ZOD_VERSIONS}"
        assert camera_anonymization is None or camera_anonymization in ZOD_CAMERA_ANONYMIZATIONS, (
            f"Camera anonymization {camera_anonymization} is not available: {ZOD_CAMERA_ANONYMIZATIONS} or None."
        )

        self._splits = list(splits)
        self._zod_data_root = Path(zod_data_root)
        self._version = version
        self._log_names = set(log_names) if log_names is not None else None
        self._options = ZodLogOptions(
            include_scans_after_keyframe=include_scans_after_keyframe,
            remove_ego_returns=remove_ego_returns,
            camera_anonymization=camera_anonymization,
            camera_annotation_maps=camera_annotation_maps,
            include_annotation_record=include_annotation_record,
            include_radar=include_radar,
            include_vehicle_data=include_vehicle_data,
        )
        self._log_entries: List[ZodLogEntry] = self._collect_log_entries()

    def _collect_log_entries(self) -> List[ZodLogEntry]:
        """Reads the entries of the selected splits from ``trainval-<subset>-<version>.json``.

        Blacklisted entries are skipped, and so are entries whose folder lacks the calibration, the ego motion or the
        lidar scans (for example while a download is incomplete).
        """
        entries: List[ZodLogEntry] = []
        missing: List[str] = []
        subsets = sorted({ZOD_SPLIT_SUBSETS[split][0] for split in self._splits})
        for subset in subsets:
            trainval_path = self._zod_data_root / ZOD_TRAINVAL_FILE.format(subset=subset, version=self._version)
            assert trainval_path.exists(), f"ZOD {subset} list {trainval_path} does not exist."
            trainval = read_json(trainval_path)
            blacklisted = {info["id"] for info in trainval.get(ZOD_BLACKLISTED_KEY, [])}
            for split in self._splits:
                split_subset, key = ZOD_SPLIT_SUBSETS[split]
                if split_subset != subset:
                    continue
                for info in trainval.get(key, []):
                    log_id = info["id"]
                    if log_id in blacklisted or (self._log_names is not None and log_id not in self._log_names):
                        continue
                    entry = zod_log_entry_from_info(info, subset, split)
                    if not all(
                        (self._zod_data_root / path).exists()
                        for path in (entry.calibration_path, entry.ego_motion_path, entry.lidar_dir)
                    ):
                        missing.append(f"{subset}/{log_id}")
                        continue
                    entries.append(entry)
            del trainval

        if missing:
            logger.warning(
                f"Skipping {len(missing)} ZOD entries without calibration, ego motion or lidar scans under "
                f"{self._zod_data_root} (first: {missing[:5]})."
            )
        logger.info(f"ZOD {self._version}: {len(entries)} logs in splits {self._splits}.")
        return entries

    def get_log_parsers(self) -> List[ZodLogParser]:  # type: ignore
        """Inherited, see superclass."""
        return [ZodLogParser(self._zod_data_root, entry, self._options) for entry in self._log_entries]

    def get_map_parsers(self) -> List[BaseMapParser]:
        """Inherited, see superclass."""
        return []  # ZOD has no maps.


@dataclass(frozen=True)
class ZodLogOptions:
    """The conversion options of :class:`ZodParser`, passed to every log parser."""

    include_scans_after_keyframe: bool = False
    remove_ego_returns: bool = True
    camera_anonymization: Optional[str] = "blur"
    camera_annotation_maps: bool = True
    include_annotation_record: bool = True
    include_radar: bool = True
    include_vehicle_data: bool = True


@dataclass
class _Stream:
    """The samples of one modality of a log, in time order."""

    times_us: np.ndarray
    modalities: List[BaseModality]


class ZodLogParser(BaseLogParser):
    """Lightweight, picklable handle to one ZOD frame, sequence or drive."""

    def __init__(self, zod_data_root: Path, entry: ZodLogEntry, options: Optional[ZodLogOptions] = None) -> None:
        self._zod_data_root = Path(zod_data_root)
        self._entry = entry
        self._options = options if options is not None else ZodLogOptions()

    def get_log_metadata(self) -> LogMetadata:
        """Inherited, see superclass."""
        return LogMetadata(
            dataset=ZOD_DATASET_NAME, split=self._entry.split, log_name=self._entry.log_id, location=None
        )

    # ------------------------------------------------------------------------------------------------------------------
    # Iteration
    # ------------------------------------------------------------------------------------------------------------------

    def iter_modalities_sync(self) -> Iterator[ModalitiesSync]:
        """Inherited, see superclass.

        One row per lidar sweep, at the time to which its points are compensated: the ego state, the sweep, and of
        every other stream (camera, radar, OxTS, vehicle signals) the sample nearest to the row within half the
        stream's period, each sample in at most one row. The keyframe row also carries the boxes, the annotation map
        and the annotation record. ``async_conversion=true`` keeps every sample of every stream instead.
        """
        log = _ZodLogData(self._zod_data_root, self._entry, self._options)
        row_times_us = log.sweep_times_us
        streams = log.streams()
        assignments = {
            name: nearest_assignment(row_times_us, stream.times_us, _tolerance_us(stream.times_us))
            for name, stream in streams.items()
        }
        keyframe_modalities = log.keyframe_modalities()
        for row, time_us in enumerate(row_times_us):
            modalities: List[BaseModality] = [log.ego_states[row], log.lidars[row]]
            for name, stream in streams.items():
                if row in assignments[name]:
                    modalities.append(stream.modalities[assignments[name][row]])
            if row == log.keyframe_sweep_index:
                modalities.extend(keyframe_modalities)
            yield ModalitiesSync(timestamp=Timestamp.from_us(int(time_us)), modalities=modalities)

    def iter_modalities_async(self) -> Iterator[BaseModality]:
        """Inherited, see superclass: every sample of every stream at its own time."""
        log = _ZodLogData(self._zod_data_root, self._entry, self._options)
        yield from log.ego_states
        yield from log.lidars
        for stream in log.streams().values():
            yield from stream.modalities
        yield from log.keyframe_modalities()


def _tolerance_us(times_us: np.ndarray) -> int:
    if len(times_us) < 2:
        return _SINGLE_SAMPLE_TOLERANCE_US
    return max(int(np.median(np.diff(np.sort(times_us)))) // 2, 1)


class _ZodLogData:
    """The data of one log, read on the worker: ego motion, calibration, sweeps, streams and keyframe annotations."""

    def __init__(self, root: Path, entry: ZodLogEntry, options: ZodLogOptions) -> None:
        self._root = root
        self._entry = entry
        self._options = options
        self._annotation_paths = dict(entry.annotation_paths)
        self.ego_motion = ZodEgoMotion.from_json(root / entry.ego_motion_path)
        self.calibration = read_json(root / entry.calibration_path)
        self.lidar_to_ego = zod_lidar_to_ego_matrix(self.calibration)
        camera_name = f"front_{options.camera_anonymization}" if options.camera_anonymization else "front"
        self.camera_metadata = zod_camera_metadata(self.calibration, camera_name)

        all_scans = sorted((root / entry.lidar_dir).glob("*.npy"))
        include_after = options.include_scans_after_keyframe or entry.subset != ZOD_FRAMES
        self.scan_paths, self.keyframe_sweep_index = select_zod_scans(all_scans, entry.keyframe_time_us, include_after)
        offset_us = entry.keyframe_time_us - zod_scan_time_us(self.scan_paths[self.keyframe_sweep_index])
        self.sweep_times_us = np.array([zod_scan_time_us(path) + offset_us for path in self.scan_paths], dtype=np.int64)
        self.ego_states = [self._ego_state(int(time_us)) for time_us in self.sweep_times_us]
        self.lidars = [self._lidar(index, path) for index, path in enumerate(self.scan_paths)]
        _warn_if_heading_off_travel_direction(entry.log_id, self.ego_states[self.keyframe_sweep_index])

    # --- ego and lidar -------------------------------------------------------------------------------------------

    def _ego_state(self, time_us: int) -> EgoStateSE3:
        return EgoStateSE3.from_imu(
            imu_se3=PoseSE3.from_transformation_matrix(self.ego_motion.pose_at(time_us)),
            metadata=ZOD_EGO_STATE_SE3_METADATA,
            timestamp=Timestamp.from_us(time_us),
            dynamic_state_se3=self.ego_motion.dynamic_state_at(time_us, ZOD_DYNAMICS_HALF_WINDOW_US),
        )

    def _lidar(self, index: int, scan_path: Path) -> ParsedLidar:
        scan_time_us = zod_scan_time_us(scan_path)
        # The points of a scan are stored in time order (checked on 310 scans): the first and the last point give the
        # sweep window without reading the file (a drive has thousands of scans).
        relative_times_us = np.load(scan_path, mmap_mode="r")["timestamp"]
        first_us, last_us = int(relative_times_us[0]), int(relative_times_us[-1])
        if first_us > last_us:
            first_us, last_us = int(relative_times_us.min()), int(relative_times_us.max())
        return ParsedLidar(
            metadata=zod_lidar_merged_metadata(self.lidar_to_ego),
            start_timestamp=Timestamp.from_us(scan_time_us + first_us),
            end_timestamp=Timestamp.from_us(scan_time_us + last_us),
            iteration=index,
            dataset_root=self._root,
            relative_path=str(scan_path.relative_to(self._root)),
            load_kwargs={
                "target_timestamp_us": int(self.sweep_times_us[index]),
                "ego_motion_path": self._entry.ego_motion_path,
                "calibration_path": self._entry.calibration_path,
                "remove_ego_returns": self._options.remove_ego_returns,
            },
        )

    def _within_ego_motion(self, time_us: int) -> bool:
        first, last = int(self.ego_motion.timestamps_us[0]), int(self.ego_motion.timestamps_us[-1])
        return first - ZOD_MAX_POSE_EXTRAPOLATION_US <= time_us <= last + ZOD_MAX_POSE_EXTRAPOLATION_US

    def _camera_to_global(self, time_us: int) -> PoseSE3:
        ego_to_global = self.ego_motion.pose_at(time_us)
        camera_to_ego = self.camera_metadata.camera_to_imu_se3.transformation_matrix
        return PoseSE3.from_transformation_matrix(ego_to_global @ camera_to_ego)

    # --- streams --------------------------------------------------------------------------------------------------

    def streams(self) -> Dict[str, _Stream]:
        """The streams besides the ego states and the sweeps, each in time order."""
        streams: Dict[str, _Stream] = {}
        cameras = self._cameras()
        if cameras:
            streams["camera"] = _stream(cameras)
        if self._options.include_radar:
            radars = self._radars()
            if radars:
                streams["radar"] = _stream(radars)
        if self._options.include_vehicle_data:
            for name, samples in self._vehicle_streams().items():
                if samples:
                    streams[name] = _stream(samples)
        return streams

    def _cameras(self) -> List[ParsedCamera]:
        anonymization = self._options.camera_anonymization
        camera_dir = dict(self._entry.camera_dirs).get(anonymization) if anonymization else None
        if camera_dir is None or not (self._root / camera_dir).is_dir():
            return []
        cameras = []
        for image_path in sorted((self._root / camera_dir).glob("*.jpg"), key=zod_scan_time_us):
            time_us = zod_scan_time_us(image_path)
            if not self._within_ego_motion(time_us):
                continue
            cameras.append(
                ParsedCamera(
                    metadata=self.camera_metadata,
                    timestamp=Timestamp.from_us(time_us),
                    camera_to_global_se3=self._camera_to_global(time_us),
                    dataset_root=self._root,
                    relative_path=image_path.relative_to(self._root),
                )
            )
        return cameras

    def _radars(self) -> List[ParsedRadar]:
        from py123d.parser.zod.zod_sensor_io import zod_radar_scan_times_us

        radar_metadata = zod_radar_metadata(self.calibration)
        if radar_metadata is None:
            return []
        merged_metadata = RadarMergedMetadata({ZOD_RADAR_ID: radar_metadata})
        radars = []
        for radar_path in self._entry.radar_paths:
            if not (self._root / radar_path).exists():
                continue
            for scan_index, time_us in sorted(zod_radar_scan_times_us(self._root / radar_path).items()):
                if not self._within_ego_motion(time_us):
                    continue
                radars.append(
                    ParsedRadar(
                        metadata=merged_metadata,
                        timestamp=Timestamp.from_us(time_us),
                        dataset_root=self._root,
                        relative_path=radar_path,
                        iteration=scan_index,
                        load_kwargs={"scan_index": scan_index, "calibration_path": self._entry.calibration_path},
                    )
                )
        return sorted(radars, key=lambda radar: radar.timestamp.time_us)

    def _vehicle_streams(self) -> Dict[str, List[BaseModality]]:
        streams: Dict[str, List[BaseModality]] = {}
        oxts_path = self._entry.oxts_path
        vehicle_data_path = self._entry.vehicle_data_path
        has_oxts = oxts_path is not None and (self._root / oxts_path).exists()
        has_vehicle_data = vehicle_data_path is not None and (self._root / vehicle_data_path).exists()
        if not (has_oxts or has_vehicle_data):
            return streams
        from py123d.parser.zod.utils.zod_vehicle_data import (
            VEHICLE_GROUP_MODALITY_IDS,
            oxts_gnss_samples,
            oxts_imu_samples,
            read_zod_oxts,
            read_zod_vehicle_data,
            satellite_gnss_samples,
            vehicle_signal_samples,
        )

        # The files cover more than the log: keep the samples within the ego poses (and the extrapolation margin).
        start_us = int(self.ego_motion.timestamps_us[0]) - ZOD_MAX_POSE_EXTRAPOLATION_US
        end_us = int(self.ego_motion.timestamps_us[-1]) + ZOD_MAX_POSE_EXTRAPOLATION_US
        if has_oxts:
            oxts = read_zod_oxts(self._root / oxts_path).clipped(start_us, end_us)  # type: ignore[operator]
            streams["oxts_imu"] = oxts_imu_samples(oxts)  # type: ignore[assignment]
            origin = read_json(self._root / self._entry.ego_motion_path).get("origin_lat_lon")
            streams["oxts_gnss"] = oxts_gnss_samples(oxts, origin)  # type: ignore[assignment]
        if has_vehicle_data:
            groups = read_zod_vehicle_data(self._root / vehicle_data_path)  # type: ignore[operator]
            groups = {group: series.clipped(start_us, end_us) for group, series in groups.items()}
            for group, modality_id in VEHICLE_GROUP_MODALITY_IDS.items():
                if group in groups:
                    streams[group] = vehicle_signal_samples(groups[group], modality_id)  # type: ignore[assignment]
            if "satellite" in groups:
                streams["satellite_gnss"] = satellite_gnss_samples(groups["satellite"])  # type: ignore[assignment]
        return streams

    # --- keyframe -------------------------------------------------------------------------------------------------

    def keyframe_modalities(self) -> List[BaseModality]:
        """The modalities of the keyframe: boxes, annotation map and annotation record, as far as annotated."""
        keyframe_us = self._entry.keyframe_time_us
        timestamp = Timestamp.from_us(int(self.sweep_times_us[self.keyframe_sweep_index]))
        modalities: List[BaseModality] = []
        boxes = self._box_detections(timestamp)
        if boxes is not None:
            modalities.append(boxes)
        if self._options.camera_annotation_maps:
            label_map = rasterize_zod_image_annotations(
                self._read_annotation("ego_road"),
                self._read_annotation("lane_markings"),
                self.camera_metadata.width,
                self.camera_metadata.height,
            )
            if label_map is not None:
                modalities.append(
                    Camera(
                        metadata=SegmentationCameraMetadata(
                            camera_metadata=self.camera_metadata,
                            segmentation_label_class=ZodCameraSegmentationLabel,
                        ),
                        image=label_map,
                        camera_to_global_se3=self._camera_to_global(keyframe_us),
                        timestamp=Timestamp.from_us(keyframe_us),
                    )
                )
        if self._options.include_annotation_record:
            record = zod_annotation_record(self._root, self._annotation_paths, self._entry.metadata_path)
            if any(value is not None for value in record.values()):
                modalities.append(
                    CustomModality(
                        data=record,
                        metadata=CustomModalityMetadata(modality_id=ZOD_ANNOTATIONS_MODALITY_ID),
                        timestamp=Timestamp.from_us(keyframe_us),
                    )
                )
        return modalities

    def _read_annotation(self, project: str) -> Optional[list]:
        path = self._annotation_paths.get(project)
        if path is None or not (self._root / path).exists():
            return None
        return read_json(self._root / path)

    def _box_detections(self, timestamp: Timestamp) -> Optional[BoxDetectionsSE3]:
        """The 3D boxes of the keyframe in the global frame (boxes in the lidar frame at the keyframe, compensated to
        ``keyframe_time``), or None if not annotated."""
        objects = self._read_annotation("object_detection")
        if objects is None:
            return None
        ego_to_global = self.ego_motion.pose_at(self._entry.keyframe_time_us)
        boxes, labels, tokens = zod_objects_to_boxes(objects, self.lidar_to_ego, ego_to_global)
        box_detections = [
            BoxDetectionSE3(
                attributes=BoxDetectionAttributes(label=label, track_token=token),
                bounding_box_se3=BoundingBoxSE3.from_array(box),
                velocity_3d=None,
            )
            for box, label, token in zip(boxes, labels, tokens)
        ]
        return BoxDetectionsSE3(
            box_detections=box_detections, timestamp=timestamp, metadata=ZOD_BOX_DETECTIONS_SE3_METADATA
        )


def _stream(modalities: Sequence[BaseModality]) -> _Stream:
    ordered = sorted(modalities, key=lambda modality: modality.timestamp.time_us)
    return _Stream(np.array([m.timestamp.time_us for m in ordered], dtype=np.int64), list(ordered))


def _warn_if_heading_off_travel_direction(log_id: str, ego_state: EgoStateSE3) -> None:
    """Warns if the ego x axis and the velocity of the ego poses disagree (ego heading off the direction of travel)."""
    dynamic_state = ego_state.dynamic_state_se3
    assert dynamic_state is not None
    velocity_x, velocity_y = dynamic_state.velocity_3d.x, dynamic_state.velocity_3d.y
    sideslip_deg = float(np.degrees(np.arctan2(abs(velocity_y), abs(velocity_x))))
    if np.hypot(velocity_x, velocity_y) > ZOD_MIN_SPEED_FOR_SIDESLIP_MPS and sideslip_deg > ZOD_MAX_EGO_SIDESLIP_DEG:
        logger.warning(
            f"ZOD {log_id}: the ego heading is {sideslip_deg:.0f} degrees off the direction of travel; "
            "its ego poses are unreliable and its sweeps will not line up."
        )


def select_zod_scans(
    scan_paths: List[Path], keyframe_time_us: int, include_scans_after_keyframe: bool = False
) -> Tuple[List[Path], int]:
    """Selects the scans of a folder, in time order: from the first one up to the keyframe scan (the scan whose
    file-name time is nearest to the keyframe time, as the devkit's ``Information.get_key_lidar_frame``), and the
    scans after it if ``include_scans_after_keyframe``.

    :return: The selected scan paths and the index of the keyframe scan among them.
    """
    assert len(scan_paths) > 0, "A ZOD folder without lidar scans."
    scan_paths = sorted(scan_paths, key=zod_scan_time_us)
    scan_times_us = np.array([zod_scan_time_us(path) for path in scan_paths], dtype=np.int64)
    keyframe_index = int(np.argmin(np.abs(scan_times_us - keyframe_time_us)))
    selected = scan_paths if include_scans_after_keyframe else scan_paths[: keyframe_index + 1]
    return selected, keyframe_index


def zod_log_entry_from_info(info: Dict, subset: str, split: str) -> ZodLogEntry:
    """Builds the :class:`ZodLogEntry` of one entry of ``trainval-<subset>-<version>.json`` (the devkit's
    ``Information``, ``zod/data_classes/info.py``). Folders absent from the entry get their devkit names."""
    entry_dir = Path(info["calibration_path"]).parent
    lidar_frames = (info.get("lidar_frames") or {}).get("velodyne") or []
    lidar_dir = Path(lidar_frames[0]["filepath"]).parent if lidar_frames else entry_dir / "lidar_velodyne"
    camera_dirs = []
    for anonymization in ZOD_CAMERA_ANONYMIZATIONS:
        frames = (info.get("camera_frames") or {}).get(f"front_{anonymization}") or []
        camera_dir = Path(frames[0]["filepath"]).parent if frames else entry_dir / f"camera_front_{anonymization}"
        camera_dirs.append((anonymization, str(camera_dir)))
    radar_paths = [str(frame["filepath"]) for frame in ((info.get("radar_frames") or {}).get("front") or [])]
    annotations = info.get("annotations") or {}
    return ZodLogEntry(
        subset=subset,
        log_id=info["id"],
        split=split,
        keyframe_time_us=zod_time_to_us(info["keyframe_time"]),
        calibration_path=str(info["calibration_path"]),
        ego_motion_path=str(info["ego_motion_path"]),
        lidar_dir=str(lidar_dir),
        metadata_path=info.get("metadata_path"),
        oxts_path=info.get("oxts_path"),
        vehicle_data_path=info.get("vehicle_data_path"),
        annotation_paths=tuple(sorted((project, str(value["filepath"])) for project, value in annotations.items())),
        camera_dirs=tuple(camera_dirs),
        radar_paths=tuple(radar_paths),
    )
