import logging
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Union

import numpy as np
import pyarrow as pa

from py123d.api.scene.arrow.modalities.arrow_barometer import ArrowBarometerWriter
from py123d.api.scene.arrow.modalities.arrow_base import ArrowBaseModalityWriter
from py123d.api.scene.arrow.modalities.arrow_box_detections_2d import ArrowBoxDetections2DWriter
from py123d.api.scene.arrow.modalities.arrow_box_detections_evidence import ArrowBoxDetectionsEvidenceWriter
from py123d.api.scene.arrow.modalities.arrow_box_detections_se3 import ArrowBoxDetectionsSE3Writer
from py123d.api.scene.arrow.modalities.arrow_camera import ArrowCameraWriter
from py123d.api.scene.arrow.modalities.arrow_custom_modality import ArrowCustomModalityWriter
from py123d.api.scene.arrow.modalities.arrow_ego_state_se3 import ArrowEgoStateSE3Writer
from py123d.api.scene.arrow.modalities.arrow_gnss import ArrowGnssWriter
from py123d.api.scene.arrow.modalities.arrow_imu import ArrowImuWriter
from py123d.api.scene.arrow.modalities.arrow_lidar import ArrowLidarWriter
from py123d.api.scene.arrow.modalities.arrow_magnetometer import ArrowMagnetometerWriter
from py123d.api.scene.arrow.modalities.arrow_radar import ArrowRadarWriter
from py123d.api.scene.arrow.modalities.arrow_traffic_light_detections import ArrowTrafficLightDetectionsWriter
from py123d.api.scene.arrow.utils.log_writer_config import LogWriterConfig
from py123d.api.scene.arrow.utils.route_utils import (
    ROUTE_POSITION_KEY,
    ROUTE_PRODUCER,
    compute_route_data,
    compute_route_data_from_waypoints,
    warn_on_position_jumps,
    write_route_position_arrow,
)
from py123d.api.scene.arrow.utils.scene_builder_utils import (
    compute_stride_from_duration,
    infer_iteration_duration_from_timestamps_us,
)
from py123d.api.scene.base_log_writer import BaseLogWriter
from py123d.api.utils.arrow_metadata_utils import (
    _NON_MODALITY_FILES,
    add_metadata_to_arrow_schema,
    get_metadata_from_arrow_schema,
    resolve_metadata_class,
)
from py123d.api.utils.cache_source_utils import build_cache_source_info
from py123d.common.frame_selection import match_frames
from py123d.common.utils.memory_utils import release_freed_memory
from py123d.common.utils.uuid_utils import create_deterministic_uuid
from py123d.datatypes import LogMetadata
from py123d.datatypes.custom.custom_modality import CustomModalityMetadata
from py123d.datatypes.detections.box_detections_2d import BoxDetections2DMetadata
from py123d.datatypes.detections.box_detections_evidence import BoxDetectionsEvidenceMetadata
from py123d.datatypes.detections.box_detections_metadata import BoxDetectionsSE3Metadata
from py123d.datatypes.detections.traffic_light_detections import TrafficLightDetectionsMetadata
from py123d.datatypes.modalities.base_modality import (
    BaseModality,
    BaseModalityMetadata,
    ModalityType,
    get_modality_key,
    get_modality_type_from_key,
)
from py123d.datatypes.sensors.barometer import BarometerMetadata
from py123d.datatypes.sensors.base_camera import BaseCameraMetadata, CameraChannelType
from py123d.datatypes.sensors.gnss import GnssMetadata
from py123d.datatypes.sensors.imu import ImuMetadata
from py123d.datatypes.sensors.lidar import LidarMergedMetadata, LidarMetadata, LidarPointsPosedAt
from py123d.datatypes.sensors.magnetometer import MagnetometerMetadata
from py123d.datatypes.sensors.radar import RadarMergedMetadata, RadarMetadata
from py123d.datatypes.vehicle_state.ego_state_metadata import EgoStateSE3Metadata
from py123d.geometry.geometry_index import PoseSE3Index
from py123d.parser.base_dataset_parser import ModalitiesSync

logger = logging.getLogger(__name__)

# Sync table column names (plain strings replacing the deleted ModalitySchema)
_SYNC_COL_UUID = "sync.uuid"
_SYNC_COL_TIMESTAMP_US = "sync.timestamp_us"
_SYNC_DIRECTIONS = ("forward", "backward", "nearest")


def nearest_sync_rows(modality_ts: np.ndarray, sync_ts: np.ndarray) -> np.ndarray:
    """The row of a modality for each sync row with the direction "nearest": the observation nearest to the sync
    time if it lies strictly within half the median period of the sync table, else -1 (a tie goes to the earlier
    observation). A sync table of one row takes the nearest observation without a window."""
    sync_ts = np.asarray(sync_ts, dtype=np.int64)
    modality_ts = np.asarray(modality_ts, dtype=np.int64)
    if len(modality_ts) == 0:
        return np.full(len(sync_ts), -1, dtype=np.int64)
    if len(sync_ts) < 2:
        return match_frames(modality_ts, sync_ts, np.iinfo(np.int64).max)
    half_period = int(np.median(np.diff(sync_ts))) // 2
    return match_frames(modality_ts, sync_ts, half_period)


def _lidar_points_posed_at(modality_key: str, schema: pa.Schema) -> List[Optional[LidarPointsPosedAt]]:
    """What the metadata of each LiDAR of a table states about the pose its points are in (none: not a LiDAR)."""
    if get_modality_type_from_key(modality_key) is not ModalityType.LIDAR:
        return []
    metadata = get_metadata_from_arrow_schema(schema, resolve_metadata_class(modality_key))
    lidars = list(metadata.values()) if isinstance(metadata, LidarMergedMetadata) else [metadata]
    return [lidar.points_posed_at for lidar in lidars]


def _is_lidar_posed_at_sweep_end(modality_key: str, schema: pa.Schema) -> bool:
    """Whether the table holds sweeps whose points are all in the ego pose at the sweep's end, by its metadata."""
    facts = _lidar_points_posed_at(modality_key, schema)
    return len(facts) > 0 and all(fact is LidarPointsPosedAt.SWEEP_END for fact in facts)


def _get_uuid_arrow_type() -> pa.DataType:
    """Gets the appropriate Arrow UUID data type based on pyarrow version."""
    if pa.__version__ >= "18.0.0":
        return pa.uuid()
    else:
        return pa.binary(16)


@dataclass(frozen=True)
class SyncConfig:
    """Configuration for deferred sync table construction.

    :param reference_column: Fully qualified column name used as the sync reference,
        e.g. ``"lidar.lidar_merged.timestamp_us"``.
    :param direction: Sync direction. ``"forward"`` uses intervals ``[ref_i, ref_{i+1})``,
        ``"backward"`` uses intervals ``(ref_{i-1}, ref_i]``.
    :param target_iteration_stride: Optional integer stride to thin the sync table.
        A stride of 2 keeps every other reference timestamp.
    :param target_iteration_duration_s: Optional target iteration duration in seconds.
        If set, stride is computed from the raw iteration duration.
        Takes priority over ``target_iteration_stride``.
    :param direction_overrides: Optional sync direction per modality type (``"camera"``, ``"lidar"``, ...), which
        replaces ``direction`` for the modalities of that type in the deferred sync table. Besides ``"forward"``
        and ``"backward"`` it may be ``"nearest"``: the observation nearest to the row's reference time if it lies
        strictly within half the period of the sync table, else none; a tie goes to the earlier observation. For
        cameras stored at the rate of the sync table (one kept image per reference time), ``"nearest"`` also
        references an image captured shortly before the reference time.
    :param extend_with: Optional modality key (e.g. ``"ego_state_se3"``) that continues the deferred sync table past
        the last reference time: one row per period of the kept reference times (rounded to whole milliseconds) as
        long as the modality has an observation within one period of the row, referenced as the nearest one. The
        route position follows the ego rows; every other modality is empty in these rows.
    """

    reference_column: str
    direction: Literal["forward", "backward"] = "forward"
    target_iteration_stride: Optional[int] = None
    target_iteration_duration_s: Optional[float] = None
    direction_overrides: Optional[Dict[str, str]] = None
    extend_with: Optional[str] = None

    def __post_init__(self):
        # Validate reference_column format: must contain at least one dot
        parts = self.reference_column.rsplit(".", 1)
        if len(parts) != 2 or not parts[0] or not parts[1]:
            raise ValueError(f"reference_column must be '<modality>.<timestamp_field>', got '{self.reference_column}'")
        if not parts[1].endswith("timestamp_us"):
            raise ValueError(f"reference_column timestamp field must end with 'timestamp_us', got '{parts[1]}'")

        # Validate stride parameters
        if self.target_iteration_stride is not None and self.target_iteration_stride < 1:
            raise ValueError(f"target_iteration_stride must be >= 1, got {self.target_iteration_stride}.")
        if self.target_iteration_duration_s is not None and self.target_iteration_duration_s <= 0:
            raise ValueError(f"target_iteration_duration_s must be > 0, got {self.target_iteration_duration_s}.")
        if self.target_iteration_stride is not None and self.target_iteration_duration_s is not None:
            logger.warning(
                "Both target_iteration_stride and target_iteration_duration_s set in SyncConfig; "
                "target_iteration_duration_s takes priority."
            )
        if self.direction not in _SYNC_DIRECTIONS[:2]:
            raise ValueError(f"direction must be 'forward' or 'backward', got '{self.direction}'.")
        for modality_type, direction in (self.direction_overrides or {}).items():
            if modality_type.upper() not in ModalityType.__members__:
                raise ValueError(f"direction_overrides: unknown modality type '{modality_type}'.")
            if direction not in _SYNC_DIRECTIONS:
                raise ValueError(
                    f"direction_overrides: direction must be one of {_SYNC_DIRECTIONS}, got '{direction}'."
                )

    def direction_of(self, modality_key: str) -> str:
        """The sync direction of a modality: its type's override, else ``direction``."""
        if self.direction_overrides:
            try:
                modality_type = get_modality_type_from_key(modality_key).serialize()
            except KeyError:  # a custom modality key without a modality-type prefix
                return self.direction
            for key, direction in self.direction_overrides.items():
                if key.lower() == modality_type:
                    return direction
        return self.direction

    @property
    def reference_modality(self) -> str:
        """The modality name, e.g. ``"lidar.lidar_merged"``."""
        return self.reference_column.rsplit(".", 1)[0]

    @property
    def reference_timestamp_field(self) -> str:
        """The timestamp field name, e.g. ``"timestamp_us"``."""
        return self.reference_column.rsplit(".", 1)[-1]


@dataclass
class ArrowLogWriterState:
    log_dir: Path
    log_metadata: LogMetadata
    modality_writers: Dict[str, ArrowBaseModalityWriter] = field(default_factory=dict)
    sync_rows: Optional[List[Dict[str, Union[bytes, int, List[int]]]]] = None
    provided_route_xyz: Optional[np.ndarray] = None
    route_ego_key: Optional[str] = None


class ArrowLogWriter(BaseLogWriter):
    def __init__(
        self,
        log_writer_config: LogWriterConfig,
        logs_root: Union[str, Path],
        sensors_root: Union[str, Path],
        ipc_compression: Optional[Literal["lz4", "zstd"]] = None,
        ipc_compression_level: Optional[int] = None,
        sync_config: Optional[SyncConfig] = None,
    ) -> None:
        """Initializes the :class:`ArrowLogWriter`.

        :param log_writer_config: The log writer configuration.
        :param logs_root: The root directory for logs.
        :param sensors_root: The root directory for sensors (e.g. MP4 video files).
        :param ipc_compression: The IPC compression method, defaults to None.
        :param ipc_compression_level: The IPC compression level, defaults to None.
        :param sync_config: Configuration for deferred sync table construction, defaults to None.
        """
        self._log_writer_config = log_writer_config
        self._logs_root = Path(logs_root)
        self._sensors_root = Path(sensors_root)
        self._ipc_compression: Optional[Literal["lz4", "zstd"]] = ipc_compression
        self._ipc_compression_level: Optional[int] = ipc_compression_level
        self._sync_config: Optional[SyncConfig] = sync_config

        self._state: Optional[ArrowLogWriterState] = None

    # Internal helpers
    # ------------------------------------------------------------------------------------------------------------------

    def _close_writers(self) -> None:
        """Close all open modality writers.

        Every writer is closed, also when an earlier one raises (for example a lidar writer whose encoding thread
        failed), so that no file or encoder session stays open; the first error is raised afterwards. The memory the
        closed writers freed (e.g. their video encoders) is then returned to the operating system, once per log.
        """
        if self._state is not None:
            first_error: Optional[BaseException] = None
            for writer in self._state.modality_writers.values():
                try:
                    writer.close()
                except Exception as error:  # noqa: BLE001 - re-raised below, after all writers are closed
                    if first_error is None:
                        first_error = error
            self._state.modality_writers.clear()
            release_freed_memory()
            if first_error is not None:
                raise first_error

    def _include_modality(self, modality_metadata: BaseModalityMetadata) -> bool:
        """Determine whether to include a modality based on the dataset converter config."""
        _include_modality: bool = True
        if (modality_metadata.modality_key in self._log_writer_config.exclude_modality_keys) or (
            modality_metadata.modality_type.serialize() in self._log_writer_config.exclude_modality_types
        ):
            _include_modality = False
        return _include_modality

    def _build_modality_writer(self, modality_metadata: BaseModalityMetadata) -> ArrowBaseModalityWriter:
        """Create the Arrow writer(s) for a single modality metadata entry."""
        assert self._state is not None, "Log writer state is not initialized."
        modality_writer: Optional[ArrowBaseModalityWriter] = None

        if isinstance(modality_metadata, EgoStateSE3Metadata):
            modality_writer = ArrowEgoStateSE3Writer(
                log_dir=self._state.log_dir,
                metadata=modality_metadata,
                ipc_compression=self._ipc_compression,
                ipc_compression_level=self._ipc_compression_level,
                infer_ego_dynamics=self._log_writer_config.infer_ego_dynamics,
            )

        elif isinstance(modality_metadata, BoxDetectionsSE3Metadata):
            modality_writer = ArrowBoxDetectionsSE3Writer(
                log_dir=self._state.log_dir,
                metadata=modality_metadata,
                ipc_compression=self._ipc_compression,
                ipc_compression_level=self._ipc_compression_level,
                infer_box_dynamics=self._log_writer_config.infer_box_dynamics,
            )

        elif isinstance(modality_metadata, BoxDetections2DMetadata):
            modality_writer = ArrowBoxDetections2DWriter(
                log_dir=self._state.log_dir,
                metadata=modality_metadata,
                ipc_compression=self._ipc_compression,
                ipc_compression_level=self._ipc_compression_level,
            )

        elif isinstance(modality_metadata, BoxDetectionsEvidenceMetadata):
            modality_writer = ArrowBoxDetectionsEvidenceWriter(
                log_dir=self._state.log_dir,
                metadata=modality_metadata,
                ipc_compression=self._ipc_compression,
                ipc_compression_level=self._ipc_compression_level,
            )

        elif isinstance(modality_metadata, TrafficLightDetectionsMetadata):
            modality_writer = ArrowTrafficLightDetectionsWriter(
                log_dir=self._state.log_dir,
                metadata=modality_metadata,
                ipc_compression=self._ipc_compression,
                ipc_compression_level=self._ipc_compression_level,
            )

        elif isinstance(modality_metadata, BaseCameraMetadata):
            camera_store_option = self._log_writer_config.camera_store_option
            if modality_metadata.channel_type in (
                CameraChannelType.SEMANTIC,
                CameraChannelType.INSTANCE,
                CameraChannelType.DEPTH,
            ):
                # Segmentation cameras are integer label maps and depth cameras are quantized integer
                # depth rasters: neither may ever use the lossy/RGB inline options (jpeg_binary /
                # png_binary / mp4), which would corrupt class ids and depth values alike. Both "path"
                # (references the original lossless single-channel PNG, read lazily at API time) and
                # "label_png" (inlines it losslessly, at whatever bit depth the raster carries — 8-bit
                # for uint8, 16-bit for uint16) are safe — so honour the dataset's store option:
                # "path" mode stores the path (fast, no per-frame PNG read), any inline mode falls back
                # to "label_png" (e.g. WOD's in-memory segmentation, which has no file path).
                camera_codec = "path" if camera_store_option == "path" else "label_png"
            else:
                camera_codec = camera_store_option
            modality_writer = ArrowCameraWriter(
                log_dir=self._state.log_dir,
                metadata=modality_metadata,
                camera_codec=camera_codec,
                ipc_compression=self._ipc_compression,
                ipc_compression_level=self._ipc_compression_level,
                video_codec_config=self._log_writer_config.video_codec_config,
            )

        elif isinstance(modality_metadata, (LidarMergedMetadata, LidarMetadata)):
            modality_writer = ArrowLidarWriter(
                log_dir=self._state.log_dir,
                metadata=modality_metadata,
                log_metadata=self._state.log_metadata,
                lidar_store_option=self._log_writer_config.lidar_store_option,
                lidar_codec=self._log_writer_config.lidar_codec,
                lidar_codec_config=self._log_writer_config.lidar_codec_config,
                ipc_compression=self._ipc_compression,
                ipc_compression_level=self._ipc_compression_level,
                encode_threads=self._log_writer_config.encode_threads,
            )

        elif isinstance(modality_metadata, (RadarMergedMetadata, RadarMetadata)):
            modality_writer = ArrowRadarWriter(
                log_dir=self._state.log_dir,
                metadata=modality_metadata,
                log_metadata=self._state.log_metadata,
                radar_store_option=self._log_writer_config.radar_store_option,
                radar_codec=self._log_writer_config.radar_codec,
                radar_codec_config=self._log_writer_config.radar_codec_config,
                ipc_compression=self._ipc_compression,
                ipc_compression_level=self._ipc_compression_level,
            )

        elif isinstance(modality_metadata, ImuMetadata):
            modality_writer = ArrowImuWriter(
                log_dir=self._state.log_dir,
                metadata=modality_metadata,
                ipc_compression=self._ipc_compression,
                ipc_compression_level=self._ipc_compression_level,
            )

        elif isinstance(modality_metadata, GnssMetadata):
            modality_writer = ArrowGnssWriter(
                log_dir=self._state.log_dir,
                metadata=modality_metadata,
                ipc_compression=self._ipc_compression,
                ipc_compression_level=self._ipc_compression_level,
            )

        elif isinstance(modality_metadata, BarometerMetadata):
            modality_writer = ArrowBarometerWriter(
                log_dir=self._state.log_dir,
                metadata=modality_metadata,
                ipc_compression=self._ipc_compression,
                ipc_compression_level=self._ipc_compression_level,
            )

        elif isinstance(modality_metadata, MagnetometerMetadata):
            modality_writer = ArrowMagnetometerWriter(
                log_dir=self._state.log_dir,
                metadata=modality_metadata,
                ipc_compression=self._ipc_compression,
                ipc_compression_level=self._ipc_compression_level,
            )

        elif isinstance(modality_metadata, CustomModalityMetadata):
            modality_writer = ArrowCustomModalityWriter(
                log_dir=self._state.log_dir,
                metadata=modality_metadata,
                ipc_compression=self._ipc_compression,
                ipc_compression_level=self._ipc_compression_level,
            )
        else:
            raise ValueError(f"Unsupported modality metadata type: {type(modality_metadata)}")

        assert modality_writer is not None, (
            f"Modality writer for {modality_metadata.modality_key} should be initialized at this point."
        )
        if self._log_writer_config.ipc_max_batch_bytes is not None:
            modality_writer.set_max_batch_bytes(self._log_writer_config.ipc_max_batch_bytes)
        return modality_writer

    def _write_single_modality(self, modality: BaseModality) -> Optional[int]:
        """Write a single modality and return its row index, or None if skipped."""
        assert self._state is not None, "Log writer is not initialized. Call reset() first."
        row_idx: Optional[int] = None
        if self._include_modality(modality.metadata):
            if modality.metadata.modality_key not in self._state.modality_writers.keys():
                self._state.modality_writers[modality.metadata.modality_key] = self._build_modality_writer(
                    modality.metadata
                )
            modality_writer = self._state.modality_writers.get(modality.metadata.modality_key)
            assert modality_writer is not None, (
                f"Modality writer for '{modality.metadata.modality_key}' should be initialized at this point."
            )
            row_idx = modality_writer.row_count
            modality_writer.write_modality(modality)
        return row_idx

    # Base class method implementations
    # ------------------------------------------------------------------------------------------------------------------

    def reset(self, log_metadata: LogMetadata) -> bool:
        """Inherited, see superclass."""
        assert self._state is None, "Log writer is already initialized. Call close() before reset()."
        log_dir: Path = self._logs_root / log_metadata.split / log_metadata.log_name
        sync_file_path = log_dir / "sync.arrow"
        _write_log: bool = False
        if not sync_file_path.exists() or self._log_writer_config.force_log_conversion:
            # The log is written to the incomplete directory, close() moves it to the log directory above.
            log_dir = self._logs_root / ".incomplete" / log_metadata.split / log_metadata.log_name
            shutil.rmtree(log_dir, ignore_errors=True)  # leftovers of a conversion that did not complete
            # Workers of a pool share the incomplete directory, and a worker's close() removes the parents it leaves
            # empty: those this mkdir has just made may be gone before it makes the log's own directory.
            for _ in range(10):
                try:
                    log_dir.mkdir(parents=True, exist_ok=True)
                    break
                except FileNotFoundError:
                    continue
            else:
                log_dir.mkdir(parents=True, exist_ok=True)
            self._state = ArrowLogWriterState(log_dir=log_dir, log_metadata=log_metadata)
            _write_log = True
        return _write_log

    def write_sync(self, modalities_sync: ModalitiesSync) -> None:
        """Inherited, see superclass."""
        assert self._state is not None, "Log writer is not initialized. Call reset() first."

        timestamp = modalities_sync.timestamp
        uuid = create_deterministic_uuid(
            split=self._state.log_metadata.split,
            log_name=self._state.log_metadata.log_name,
            timestamp_us=timestamp.time_us,
        )
        sync_row_indices: Dict[str, Union[bytes, int, List[int]]] = {
            "sync.uuid": uuid.bytes,
            "sync.timestamp_us": [timestamp.time_us],
        }
        for modality in modalities_sync.modalities:
            row_idx = self._write_single_modality(modality)
            if row_idx is not None:
                sync_row_indices[modality.metadata.modality_key] = [row_idx]

        if self._state.sync_rows is None:
            self._state.sync_rows = []
        assert isinstance(self._state.sync_rows, list), "Expected sync_rows to be a list."
        self._state.sync_rows.append(sync_row_indices)

    def write_async(self, modality: BaseModality) -> None:
        """Inherited, see superclass."""
        assert self._state is not None, "Log writer is not initialized. Call reset() first."
        assert self._state.sync_rows is None, (
            "Calling ``write_async`` after ``write_sync`` is not supported in the current implementation."
        )
        self._write_single_modality(modality)

    def close(self, incomplete: bool = False) -> None:
        """Inherited, see superclass."""
        if self._state is not None:
            self._close_writers()

            # Must precede the sync table build: it reads the finalized ego Arrow file
            # and hands each frame's route progress to the sync table as a column.
            if self._log_writer_config.write_route or self._state.provided_route_xyz is not None:
                self._compute_and_write_route()

            if self._state.sync_rows is not None:
                self._build_sync_table_from_rows()
            else:
                # Modality writers are already closed so Arrow files are finalized and readable.
                # Read back the files to build the sync table.
                self._build_deferred_sync_table()

            # A complete log is moved out of the incomplete directory. Files already in the log directory
            # are kept, e.g. a per-log map. The sync table marks a log as converted and goes last.
            if not incomplete:
                log_dir = self._logs_root / self._state.log_metadata.split / self._state.log_metadata.log_name
                log_dir.mkdir(parents=True, exist_ok=True)
                for file_path in sorted(self._state.log_dir.iterdir(), key=lambda path: path.name == "sync.arrow"):
                    file_path.replace(log_dir / file_path.name)
                os.removedirs(self._state.log_dir)  # also removes the parent directories, if empty

        self._state = None

    # ------------------------------------------------------------------------------------------------------------------
    # Route helpers
    # ------------------------------------------------------------------------------------------------------------------

    def set_route(self, route_xyz: np.ndarray) -> None:
        """Provide the log's route explicitly instead of deriving it from ego odometry.

        Call between :meth:`reset` and :meth:`close`, e.g. with a planner's waypoints.
        Per-frame progress then becomes the ego's monotone projection onto this route.

        :param route_xyz: Route waypoints in the ego odometry frame, shape (M, 3), in driving order.
        """
        assert self._state is not None, "Log writer is not initialized. Call reset() first."
        self._state.provided_route_xyz = np.asarray(route_xyz, dtype=np.float64)

    def _read_ego_positions(self) -> Optional[tuple[np.ndarray, np.ndarray]]:
        """Read (XYZ positions, timestamps in us) from the finalized ego Arrow file, or None if absent."""
        assert self._state is not None
        ego_key = ModalityType.EGO_STATE_SE3.serialize()
        ego_path = self._state.log_dir / f"{ego_key}.arrow"
        if not ego_path.exists():
            return None
        with pa.memory_map(str(ego_path), "r") as source:
            ego_table = pa.ipc.open_file(source).read_all()
        if ego_table.num_rows == 0:
            return None
        pose_array = ego_table.combine_chunks().column(f"{ego_key}.imu_se3").chunk(0)
        poses = pose_array.flatten().to_numpy(zero_copy_only=False).reshape(-1, len(PoseSE3Index))
        return poses[:, : PoseSE3Index.Z + 1], ego_table[f"{ego_key}.timestamp_us"].to_numpy()

    def _compute_and_write_route(self) -> None:
        """Write the ``route_position`` modality: polyline in its metadata, per-frame
        positions as rows.

        The route is the provided waypoints when :meth:`set_route` was called, otherwise
        the driven path derived from ego odometry (no-op when the log has neither). A
        provided route without ego frames still writes the file — zero rows, polyline in
        the metadata.
        """
        assert self._state is not None
        resolution_m = self._log_writer_config.route_resolution_m
        ego = self._read_ego_positions()
        ego_positions = ego[0] if ego is not None else None
        if ego is not None:
            warn_on_position_jumps(ego[0], ego[1], context=str(self._state.log_dir.name))

        ego_key = ModalityType.EGO_STATE_SE3.serialize()
        external_sources: Optional[List[str]] = None
        if self._state.provided_route_xyz is not None:
            route_data = compute_route_data_from_waypoints(self._state.provided_route_xyz, ego_positions, resolution_m)
            source = "provided"
            external_sources = ["route waypoints provided via ArrowLogWriter.set_route"]
        elif ego_positions is not None:
            route_data = compute_route_data(ego_positions, resolution_m)
            source = ego_key
        else:
            return
        if route_data is None:
            return

        has_progress = route_data.progress_m is not None
        cache_source_info = build_cache_source_info(
            log_dir=self._state.log_dir,
            computed_by=ROUTE_PRODUCER,
            source_columns={ego_key: ["imu_se3"]} if ego is not None else {},
            external_sources=external_sources,
        )
        write_route_position_arrow(
            log_dir=self._state.log_dir,
            timestamps_us=ego[1] if has_progress and ego is not None else np.empty(0, dtype=np.int64),
            progress_m=(route_data.progress_m if has_progress and route_data.progress_m is not None else np.empty(0)),
            route_metadata=route_data.to_route_metadata(resolution_m, source, cache_source_info),
            ipc_compression=self._ipc_compression,
            ipc_compression_level=self._ipc_compression_level,
        )
        if has_progress:
            self._state.route_ego_key = ModalityType.EGO_STATE_SE3.serialize()

    # ------------------------------------------------------------------------------------------------------------------
    # Sync table helpers
    # ------------------------------------------------------------------------------------------------------------------

    def _write_sync_arrow_file(self, schema: pa.Schema, rows: List[Dict[str, Any]]) -> None:
        """Write the sync Arrow IPC file from pre-built rows.

        This is intentionally kept separate from modality writers — it writes directly
        to ``sync.arrow`` via a standalone IPC writer.

        :param schema: The Arrow schema for the sync table.
        :param rows: Each element is a single-row dict (values are single-element lists).
        """
        assert self._state is not None

        # Route positions are 1:1 with ego rows, so each frame's route_position index is
        # its ego index. The deferred sync build discovers the modality file itself and
        # already carries the column; only the sync-rows path needs it added here.
        route_ego_key = self._state.route_ego_key
        if route_ego_key in schema.names and ROUTE_POSITION_KEY not in schema.names:
            schema = schema.append(pa.field(ROUTE_POSITION_KEY, pa.int64()))
            for row in rows:
                row[ROUTE_POSITION_KEY] = [row[route_ego_key][0]]

        schema = add_metadata_to_arrow_schema(schema, self._state.log_metadata)
        sync_path = self._state.log_dir / "sync.arrow"

        options = None
        if self._ipc_compression is not None:
            options = pa.ipc.IpcWriteOptions(
                compression=pa.Codec(self._ipc_compression, compression_level=self._ipc_compression_level)
            )

        # Merge single-row dicts into one multi-row dict so the entire sync
        # table is written as a single record batch (avoids 1-row-per-batch
        # chunking which hurts downstream read performance).
        merged: Dict[str, List[Any]] = {col: [] for col in schema.names}
        for row in rows:
            for col in schema.names:
                merged[col].append(row[col][0])

        source = pa.OSFile(str(sync_path), "wb")
        writer = pa.ipc.new_file(source, schema=schema, options=options)
        try:
            writer.write_batch(pa.record_batch(merged, schema=schema))
        finally:
            writer.close()
            source.close()

    def _build_sync_table_from_rows(self) -> None:
        """Build the sync table from rows collected via :meth:`write_sync`.

        In sync mode each row has a scalar ``int64`` index per modality (one-to-one mapping).
        """
        assert self._state is not None
        assert self._state.sync_rows is not None

        if not self._state.sync_rows:
            return

        # Collect all modality keys that appear across rows (preserving insertion order).
        modality_keys: List[str] = []
        seen: set = set()
        for row in self._state.sync_rows:
            for key in row:
                if key not in seen and key not in {_SYNC_COL_UUID, _SYNC_COL_TIMESTAMP_US}:
                    modality_keys.append(key)
                    seen.add(key)

        # Build schema: uuid, timestamp_us, then one int64 column per modality.
        uuid_type = _get_uuid_arrow_type()
        fields: List[pa.Field] = [
            pa.field(_SYNC_COL_UUID, uuid_type),
            pa.field(_SYNC_COL_TIMESTAMP_US, pa.int64()),
        ]
        for key in modality_keys:
            fields.append(pa.field(key, pa.int64()))
        schema = pa.schema(fields)

        # Normalize rows: ensure every row has all columns (None for missing modalities).
        normalized_rows: List[Dict[str, Any]] = []
        for row in self._state.sync_rows:
            normalized: Dict[str, Any] = {
                _SYNC_COL_UUID: [row[_SYNC_COL_UUID]],
                _SYNC_COL_TIMESTAMP_US: row[_SYNC_COL_TIMESTAMP_US],
            }
            for key in modality_keys:
                normalized[key] = row.get(key, [None])
            normalized_rows.append(normalized)

        self._write_sync_arrow_file(schema, normalized_rows)

    def _resolve_sync_stride(self, ref_ts_array: np.ndarray) -> int:
        """Resolve the effective stride for sync table thinning.

        :param ref_ts_array: The reference modality timestamp array.
        :return: Integer stride (1 means no thinning).
        :raises ValueError: If duration-based stride is infeasible.
        """
        assert self._sync_config is not None
        effective_stride: int = 1

        if self._sync_config.target_iteration_duration_s is not None:
            raw_duration_s = infer_iteration_duration_from_timestamps_us(ref_ts_array)
            computed = compute_stride_from_duration(self._sync_config.target_iteration_duration_s, raw_duration_s)
            if computed is None:
                raise ValueError(
                    f"Cannot achieve target_iteration_duration_s="
                    f"{self._sync_config.target_iteration_duration_s}s "
                    f"with raw iteration duration={raw_duration_s}s."
                )
            effective_stride = computed
        elif self._sync_config.target_iteration_stride is not None:
            effective_stride = self._sync_config.target_iteration_stride

        return effective_stride

    def _build_deferred_sync_table(self) -> None:
        """Build the sync table by reading timestamps from the written Arrow files.

        After all modality writers have been closed, this method scans the log directory
        for ``*.arrow`` files, extracts timestamp columns (columns ending in
        ``timestamp_us``), and builds the sync table using the reference modality
        from :class:`SyncConfig`.

        Lidars have two timestamp columns (``timestamp_us`` and ``end_timestamp_us``).
        Which one to use is determined by the :attr:`SyncConfig.reference_column` when
        the lidar is the reference modality. For non-reference lidar addons, the end is used
        where the points are in the pose at the end of their sweep (``SWEEP_END``, whose boxes
        and ego state carry that time too), otherwise the first ``*timestamp_us`` column.

        When ``target_iteration_stride`` or ``target_iteration_duration_s`` is set in
        :class:`SyncConfig`, the sync table is thinned by keeping only every *stride*-th
        reference timestamp.
        """
        assert self._state is not None
        assert self._sync_config is not None, "SyncConfig is required for deferred sync."

        ref_modality_key = self._sync_config.reference_modality
        ref_timestamp_field = self._sync_config.reference_timestamp_field

        # Read timestamps from all written Arrow files using memory-mapped I/O.
        modality_timestamps: Dict[str, np.ndarray] = {}  # modality_key -> int64 timestamps
        posed_at_sync_ego_state: List[str] = []  # LiDARs with points in the pose of their sync row's ego state

        for arrow_path in sorted(self._state.log_dir.glob("*.arrow")):
            if arrow_path.name in _NON_MODALITY_FILES:
                continue

            modality_key = arrow_path.stem

            source = pa.memory_map(str(arrow_path), "r")
            reader = pa.ipc.open_file(source)
            table = reader.read_all()

            # Find the timestamp column: use the specific field for the reference modality,
            # otherwise pick the first column ending in "timestamp_us".
            ts_col_name: Optional[str] = None
            if modality_key == ref_modality_key:
                ts_col_name = f"{modality_key}.{ref_timestamp_field}"
            elif _is_lidar_posed_at_sweep_end(modality_key, table.schema):
                ts_col_name = f"{modality_key}.end_timestamp_us"
            else:
                for col_name in table.column_names:
                    if col_name.endswith(".timestamp_us"):
                        ts_col_name = col_name
                        break

            if ts_col_name is None or ts_col_name not in table.column_names:
                raise ValueError(
                    f"Timestamp column '{ts_col_name}' not found in '{arrow_path}'. "
                    f"Available columns: {table.column_names}"
                )

            ts_array = table.column(ts_col_name).to_numpy()
            if len(ts_array) > 1 and not np.all(np.diff(ts_array) >= 0):
                raise ValueError(
                    f"Timestamps in '{arrow_path}' column '{ts_col_name}' are not monotonically non-decreasing."
                )
            modality_timestamps[modality_key] = ts_array
            if LidarPointsPosedAt.SYNC_EGO_STATE in _lidar_points_posed_at(modality_key, table.schema):
                posed_at_sync_ego_state.append(modality_key)

        # Extract reference timestamps.
        if ref_modality_key not in modality_timestamps:
            raise ValueError(
                f"Reference modality '{ref_modality_key}' not found among written Arrow files "
                f"({list(modality_timestamps.keys())}). Cannot build sync table."
            )

        # The ego state of a sweep stored in its sync row's ego pose (SYNC_EGO_STATE) lies within the sweep. Built from
        # time stamps, the table gives each such sweep its own ego state only when the sweep's start is the reference
        # and the ego state is taken forward from it; otherwise a sweep lands on the row of the ego state before or
        # after its own, which the reader cannot tell. (Ego states whose time stamps are off, as in PandaSet log 054,
        # land on other sweeps' rows even so: such logs need a synchronous conversion.)
        ego_key = get_modality_key(ModalityType.EGO_STATE_SE3)
        ego_direction = self._sync_config.direction_of(ego_key)
        for modality_key in posed_at_sync_ego_state:
            reference = self._sync_config.reference_column
            if ego_key in modality_timestamps and (
                reference != f"{modality_key}.timestamp_us" or ego_direction != "forward"
            ):
                raise ValueError(
                    f"{modality_key} stores its points in the pose of the ego state on their sync row "
                    f"(SYNC_EGO_STATE). A sync table built from time stamps gives each sweep its own ego state only "
                    f"with the reference column {modality_key}.timestamp_us and the ego state's direction 'forward', "
                    f"not {reference} and '{ego_direction}'. Convert synchronously (async_conversion=false) or set "
                    f"the SyncConfig so."
                )

        ref_ts_array = modality_timestamps[ref_modality_key]
        sync_modality_keys = list(modality_timestamps.keys())

        # Resolve stride and compute which reference indices to keep.
        effective_stride = self._resolve_sync_stride(ref_ts_array)
        kept_ref_indices = np.arange(0, len(ref_ts_array), effective_stride)

        # Build schema: uuid, timestamp_us, then one int64 column per modality.
        uuid_type = _get_uuid_arrow_type()
        fields: List[pa.Field] = [
            pa.field(_SYNC_COL_UUID, uuid_type),
            pa.field(_SYNC_COL_TIMESTAMP_US, pa.int64()),
        ]
        for modality_key in sync_modality_keys:
            fields.append(pa.field(modality_key, pa.int64()))
        schema = pa.schema(fields)

        # Modalities with the direction "nearest": all rows at once, within half the period of the sync table.
        kept_ref_ts = ref_ts_array[kept_ref_indices].astype(np.int64)
        nearest_rows: Dict[str, np.ndarray] = {}
        for modality_key in sync_modality_keys:
            if self._sync_config.direction_of(modality_key) == "nearest":
                nearest_rows[modality_key] = nearest_sync_rows(modality_timestamps[modality_key], kept_ref_ts)

        # Build one sync row per kept reference timestamp, picking the single closest
        # modality observation within the interval defined by the sync direction.
        sync_rows: List[Dict[str, Any]] = []
        for kept_pos in range(len(kept_ref_indices)):
            ref_idx = int(kept_ref_indices[kept_pos])
            ref_ts = int(ref_ts_array[ref_idx])
            sync_addon_data: Dict[str, Optional[int]] = {}

            for modality_key in sync_modality_keys:
                ts_arr = modality_timestamps[modality_key]
                direction = self._sync_config.direction_of(modality_key)

                if direction == "nearest":
                    row = int(nearest_rows[modality_key][kept_pos])
                    best_idx = row if row >= 0 else None
                elif direction == "forward":
                    # Interval: [ref_ts, next_kept_ref_ts) — pick first (closest to sync ts)
                    lo = int(np.searchsorted(ts_arr, ref_ts, side="left"))
                    if kept_pos + 1 < len(kept_ref_indices):
                        next_ref_ts = int(ref_ts_array[int(kept_ref_indices[kept_pos + 1])])
                        hi = int(np.searchsorted(ts_arr, next_ref_ts, side="left"))
                    else:
                        hi = len(ts_arr)
                    best_idx = lo if lo < hi else None
                else:
                    # Interval: (prev_kept_ref_ts, ref_ts] — pick last (closest to sync ts)
                    if kept_pos > 0:
                        prev_ref_ts = int(ref_ts_array[int(kept_ref_indices[kept_pos - 1])])
                        lo = int(np.searchsorted(ts_arr, prev_ref_ts, side="right"))
                    else:
                        lo = 0
                    hi = int(np.searchsorted(ts_arr, ref_ts, side="right"))
                    best_idx = hi - 1 if lo < hi else None

                sync_addon_data[modality_key] = best_idx

            sync_uuid = create_deterministic_uuid(
                split=self._state.log_metadata.split,
                log_name=self._state.log_metadata.log_name,
                timestamp_us=ref_ts,
            )

            sync_row: Dict[str, Any] = {
                _SYNC_COL_UUID: [sync_uuid.bytes],
                _SYNC_COL_TIMESTAMP_US: [ref_ts],
            }
            for modality_key, best_index in sync_addon_data.items():
                sync_row[modality_key] = [best_index]
            sync_rows.append(sync_row)

        extend_key = self._sync_config.extend_with
        if extend_key is not None and extend_key in modality_timestamps and len(kept_ref_ts) > 1:
            period_us = int(round(float(np.median(np.diff(kept_ref_ts))) / 1000.0)) * 1000
            extend_ts_array = modality_timestamps[extend_key].astype(np.int64)
            num_extra_rows = max(0, int(extend_ts_array[-1] - kept_ref_ts[-1]) // period_us)
            extra_ts = kept_ref_ts[-1] + period_us * np.arange(1, num_extra_rows + 1, dtype=np.int64)
            extra_rows = match_frames(extend_ts_array, extra_ts, period_us + 1)
            # The table ends before the first row without an observation within one period.
            gaps = np.flatnonzero(extra_rows < 0)
            if len(gaps):
                extra_ts, extra_rows = extra_ts[: gaps[0]], extra_rows[: gaps[0]]
            linked_keys = {extend_key}
            if extend_key == ModalityType.EGO_STATE_SE3.serialize():
                linked_keys.add(ROUTE_POSITION_KEY)
            for row_ts, row_idx in zip(extra_ts.tolist(), extra_rows.tolist()):
                sync_uuid = create_deterministic_uuid(
                    split=self._state.log_metadata.split,
                    log_name=self._state.log_metadata.log_name,
                    timestamp_us=row_ts,
                )
                sync_row = {_SYNC_COL_UUID: [sync_uuid.bytes], _SYNC_COL_TIMESTAMP_US: [row_ts]}
                for modality_key in sync_modality_keys:
                    sync_row[modality_key] = [row_idx if modality_key in linked_keys else None]
                sync_rows.append(sync_row)

        self._write_sync_arrow_file(schema, sync_rows)
