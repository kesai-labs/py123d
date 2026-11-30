"""Parser of the Zenseact Open Dataset (ZOD) Frames: one 123D log per frame."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple, Union

import numpy as np

from py123d.datatypes import (
    BoxDetectionAttributes,
    BoxDetectionSE3,
    BoxDetectionsSE3,
    EgoStateSE3,
    LogMetadata,
    Timestamp,
)
from py123d.geometry import BoundingBoxSE3, PoseSE3
from py123d.parser.base_dataset_parser import (
    BaseDatasetParser,
    BaseLogParser,
    BaseMapParser,
    ModalitiesSync,
    ParsedLidar,
)
from py123d.parser.zod.utils.zod_constants import (
    ZOD_BLACKLISTED_KEY,
    ZOD_BOX_DETECTIONS_SE3_METADATA,
    ZOD_DATASET_NAME,
    ZOD_DYNAMICS_HALF_WINDOW_US,
    ZOD_EGO_STATE_SE3_METADATA,
    ZOD_MAX_EGO_SIDESLIP_DEG,
    ZOD_MIN_SPEED_FOR_SIDESLIP_MPS,
    ZOD_SPLIT_KEYS,
    ZOD_SPLITS,
    ZOD_TRAINVAL_FILE,
    ZOD_VERSIONS,
)
from py123d.parser.zod.utils.zod_utils import (
    ZodEgoMotion,
    read_json,
    zod_lidar_merged_metadata,
    zod_lidar_to_ego_matrix,
    zod_objects_to_boxes,
    zod_scan_time_us,
    zod_time_to_us,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ZodFrameEntry:
    """The paths and times of one ZOD frame, relative to the data root."""

    frame_id: str
    split: str
    keyframe_time_us: int
    calibration_path: str
    ego_motion_path: str
    lidar_dir: str
    object_detection_path: Optional[str]


class ZodParser(BaseDatasetParser):
    """Dataset parser for the Zenseact Open Dataset (ZOD) Frames.

    Each frame becomes one log. Its sweeps are the lidar scans in the frame folder from the first one up to the keyframe
    scan (the scan nearest to ``keyframe_time``), each motion compensated into the reference frame at one time. The 3D
    boxes are attached to the keyframe sweep. ZOD Frames has no maps.
    """

    def __init__(
        self,
        splits: List[str],
        zod_data_root: Union[Path, str],
        version: str = "full",
        log_names: Optional[List[str]] = None,
        include_scans_after_keyframe: bool = False,
        remove_ego_returns: bool = True,
    ) -> None:
        """Initializes the :class:`ZodParser`.

        :param splits: Splits to convert, any of ``'zod_train'`` and ``'zod_val'``.
        :param zod_data_root: Root of the ZOD download, holding ``trainval-frames-<version>.json`` and ``single_frames/``.
        :param version: ``'full'`` or ``'mini'``, selects ``trainval-frames-<version>.json``.
        :param log_names: Optional frame ids to convert (e.g. ``['009158']``); None converts all frames of the splits.
        :param include_scans_after_keyframe: Also converts the scans after the keyframe present in the frame folder
            (the mini version has 10 of them, the full version none).
        :param remove_ego_returns: Drops the points that hit the ego vehicle (inside the devkit's ego-returns box).
        """
        for split in splits:
            assert split in ZOD_SPLITS, f"Split {split} is not available. Available splits: {ZOD_SPLITS}"
        assert version in ZOD_VERSIONS, f"Version {version} is not available. Available versions: {ZOD_VERSIONS}"

        self._splits = list(splits)
        self._zod_data_root = Path(zod_data_root)
        self._version = version
        self._log_names = set(log_names) if log_names is not None else None
        self._include_scans_after_keyframe = include_scans_after_keyframe
        self._remove_ego_returns = remove_ego_returns
        self._frame_entries: List[ZodFrameEntry] = self._collect_frame_entries()

    def _collect_frame_entries(self) -> List[ZodFrameEntry]:
        """Reads the frames of the selected splits from ``trainval-frames-<version>.json``.

        Frames listed as blacklisted are skipped, and so are frames whose folder lacks the calibration, the ego motion
        or the lidar scans (for example while a download is incomplete).
        """
        trainval_path = self._zod_data_root / ZOD_TRAINVAL_FILE.format(version=self._version)
        assert trainval_path.exists(), f"ZOD frame list {trainval_path} does not exist."
        trainval = read_json(trainval_path)
        blacklisted = {info["id"] for info in trainval.get(ZOD_BLACKLISTED_KEY, [])}

        entries: List[ZodFrameEntry] = []
        missing: List[str] = []
        for split in self._splits:
            for info in trainval.get(ZOD_SPLIT_KEYS[split], []):
                frame_id = info["id"]
                if frame_id in blacklisted or (self._log_names is not None and frame_id not in self._log_names):
                    continue
                entry = _frame_entry_from_info(info, split)
                if not all(
                    (self._zod_data_root / path).exists()
                    for path in (entry.calibration_path, entry.ego_motion_path, entry.lidar_dir)
                ):
                    missing.append(frame_id)
                    continue
                entries.append(entry)
        del trainval

        if missing:
            logger.warning(
                f"Skipping {len(missing)} ZOD frames without calibration, ego motion or lidar scans under "
                f"{self._zod_data_root} (first: {missing[:5]})."
            )
        logger.info(f"ZOD {self._version}: {len(entries)} frames in splits {self._splits}.")
        return entries

    def get_log_parsers(self) -> List[ZodLogParser]:  # type: ignore
        """Inherited, see superclass."""
        return [
            ZodLogParser(
                zod_data_root=self._zod_data_root,
                frame_entry=entry,
                include_scans_after_keyframe=self._include_scans_after_keyframe,
                remove_ego_returns=self._remove_ego_returns,
            )
            for entry in self._frame_entries
        ]

    def get_map_parsers(self) -> List[BaseMapParser]:
        """Inherited, see superclass."""
        return []  # ZOD Frames has no maps.


class ZodLogParser(BaseLogParser):
    """Lightweight, picklable handle to one ZOD frame."""

    def __init__(
        self,
        zod_data_root: Path,
        frame_entry: ZodFrameEntry,
        include_scans_after_keyframe: bool = False,
        remove_ego_returns: bool = True,
    ) -> None:
        self._zod_data_root = Path(zod_data_root)
        self._frame_entry = frame_entry
        self._include_scans_after_keyframe = include_scans_after_keyframe
        self._remove_ego_returns = remove_ego_returns

    def get_log_metadata(self) -> LogMetadata:
        """Inherited, see superclass."""
        return LogMetadata(
            dataset=ZOD_DATASET_NAME,
            split=self._frame_entry.split,
            log_name=self._frame_entry.frame_id,
            location=None,
        )

    def iter_modalities_sync(self) -> Iterator[ModalitiesSync]:
        """Inherited, see superclass.

        One synchronized frame per selected scan, at the time to which its points are compensated. The keyframe scan is
        compensated to ``keyframe_time`` (the camera time, at which the boxes are annotated), every other scan to its
        file-name time plus the same offset (about 28 ms, when the VLS-128 faces forward).
        """
        entry = self._frame_entry
        root = self._zod_data_root
        ego_motion = ZodEgoMotion.from_json(root / entry.ego_motion_path)
        lidar_to_ego = zod_lidar_to_ego_matrix(read_json(root / entry.calibration_path))
        lidar_metadata = zod_lidar_merged_metadata(lidar_to_ego)

        scan_paths, keyframe_index = select_zod_scans(
            sorted((root / entry.lidar_dir).glob("*.npy")),
            entry.keyframe_time_us,
            self._include_scans_after_keyframe,
        )
        keyframe_scan_time_us = zod_scan_time_us(scan_paths[keyframe_index])
        offset_us = entry.keyframe_time_us - keyframe_scan_time_us

        for index, scan_path in enumerate(scan_paths):
            scan_time_us = zod_scan_time_us(scan_path)
            target_time_us = scan_time_us + offset_us
            timestamp = Timestamp.from_us(target_time_us)

            ego_to_global = ego_motion.pose_at(target_time_us)
            ego_state = EgoStateSE3.from_imu(
                imu_se3=PoseSE3.from_transformation_matrix(ego_to_global),
                metadata=ZOD_EGO_STATE_SE3_METADATA,
                timestamp=timestamp,
                dynamic_state_se3=ego_motion.dynamic_state_at(target_time_us, ZOD_DYNAMICS_HALF_WINDOW_US),
            )

            relative_times_us = np.load(scan_path, mmap_mode="r")["timestamp"]
            parsed_lidar = ParsedLidar(
                metadata=lidar_metadata,
                start_timestamp=Timestamp.from_us(scan_time_us + int(relative_times_us.min())),
                end_timestamp=Timestamp.from_us(scan_time_us + int(relative_times_us.max())),
                iteration=index,
                dataset_root=root,
                relative_path=str(scan_path.relative_to(root)),
                load_kwargs={
                    "target_timestamp_us": int(target_time_us),
                    "ego_motion_path": entry.ego_motion_path,
                    "calibration_path": entry.calibration_path,
                    "remove_ego_returns": self._remove_ego_returns,
                },
            )

            modalities = [ego_state, parsed_lidar]
            if index == keyframe_index:
                _warn_if_heading_off_travel_direction(entry.frame_id, ego_state)
                box_detections = self._get_box_detections(lidar_to_ego, ego_to_global, timestamp)
                if box_detections is not None:
                    modalities.append(box_detections)
            yield ModalitiesSync(timestamp=timestamp, modalities=modalities)

    def _get_box_detections(
        self, lidar_to_ego: np.ndarray, ego_to_global: np.ndarray, timestamp: Timestamp
    ) -> Optional[BoxDetectionsSE3]:
        """The 3D boxes of the frame in the global frame, or None if the frame has no object annotation file."""
        relative_path = self._frame_entry.object_detection_path
        if relative_path is None or not (self._zod_data_root / relative_path).exists():
            logger.warning(f"ZOD frame {self._frame_entry.frame_id} has no object detection annotation.")
            return None
        objects = read_json(self._zod_data_root / relative_path)
        boxes, labels, tokens = zod_objects_to_boxes(objects, lidar_to_ego, ego_to_global)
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


def _warn_if_heading_off_travel_direction(frame_id: str, ego_state: EgoStateSE3) -> None:
    """Warns if the ego x axis and the velocity of the ego poses disagree (ego heading off the direction of travel)."""
    dynamic_state = ego_state.dynamic_state_se3
    assert dynamic_state is not None
    velocity_x, velocity_y = dynamic_state.velocity_3d.x, dynamic_state.velocity_3d.y
    sideslip_deg = float(np.degrees(np.arctan2(abs(velocity_y), abs(velocity_x))))
    if np.hypot(velocity_x, velocity_y) > ZOD_MIN_SPEED_FOR_SIDESLIP_MPS and sideslip_deg > ZOD_MAX_EGO_SIDESLIP_DEG:
        logger.warning(
            f"ZOD frame {frame_id}: the ego heading is {sideslip_deg:.0f} degrees off the direction of travel; "
            "its ego poses are unreliable and its sweeps will not line up."
        )


def select_zod_scans(
    scan_paths: List[Path], keyframe_time_us: int, include_scans_after_keyframe: bool = False
) -> Tuple[List[Path], int]:
    """Selects the scans of a frame folder, in time order: from the first one up to the keyframe scan (the scan whose
    file-name time is nearest to the keyframe time, as the devkit's ``Information.get_key_lidar_frame``), and the
    scans after it if ``include_scans_after_keyframe``.

    :return: The selected scan paths and the index of the keyframe scan among them.
    """
    assert len(scan_paths) > 0, "A ZOD frame folder without lidar scans."
    scan_paths = sorted(scan_paths, key=zod_scan_time_us)
    scan_times_us = np.array([zod_scan_time_us(path) for path in scan_paths], dtype=np.int64)
    keyframe_index = int(np.argmin(np.abs(scan_times_us - keyframe_time_us)))
    selected = scan_paths if include_scans_after_keyframe else scan_paths[: keyframe_index + 1]
    return selected, keyframe_index


def _frame_entry_from_info(info: Dict, split: str) -> ZodFrameEntry:
    """Builds the :class:`ZodFrameEntry` of one frame info of ``trainval-frames-<version>.json``."""
    frame_id = info["id"]
    frame_dir = Path(info["calibration_path"]).parent
    lidar_frames = info.get("lidar_frames", {}).get("velodyne", [])
    lidar_dir = Path(lidar_frames[0]["filepath"]).parent if lidar_frames else frame_dir / "lidar_velodyne"
    object_detection = info.get("annotations", {}).get("object_detection")
    return ZodFrameEntry(
        frame_id=frame_id,
        split=split,
        keyframe_time_us=zod_time_to_us(info["keyframe_time"]),
        calibration_path=str(info["calibration_path"]),
        ego_motion_path=str(info["ego_motion_path"]),
        lidar_dir=str(lidar_dir),
        object_detection_path=str(object_detection["filepath"]) if object_detection else None,
    )
