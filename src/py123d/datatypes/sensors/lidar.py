from __future__ import annotations

from typing import Any, Dict, Iterator, List, Mapping, Optional, Type, Union

import numpy as np
import numpy.typing as npt

from py123d.common.utils.enums import SerialIntEnum
from py123d.datatypes.modalities.base_modality import BaseModality, BaseModalityMetadata, ModalityType
from py123d.datatypes.sensors.lidar_segmentation_label import (
    LidarSegmentationLabel,
    resolve_lidar_segmentation_label_class,
)
from py123d.datatypes.time.timestamp import Timestamp
from py123d.geometry import Point3DIndex, PoseSE3


class LidarID(SerialIntEnum):
    """Enumeration of Lidar sensors, in multi-sensor setups."""

    LIDAR_UNKNOWN = 0
    """Unknown Lidar type."""

    LIDAR_MERGED = 1
    """Merged sensor Lidar type"""

    LIDAR_TOP = 2
    """Top-facing Lidar type."""

    LIDAR_FRONT = 3
    """Front-facing Lidar type."""

    LIDAR_SIDE_LEFT = 4
    """Left-side Lidar type."""

    LIDAR_SIDE_RIGHT = 5
    """Right-side Lidar type."""

    LIDAR_BACK = 6
    """Back-facing Lidar type."""

    LIDAR_DOWN = 7
    """Down-facing Lidar type."""

    LIDAR_FRONT_LEFT = 8
    """Front-left corner Lidar type."""

    LIDAR_FRONT_RIGHT = 9
    """Front-right corner Lidar type."""

    LIDAR_AEVAS_JOINED = 10
    """Joint point cloud of multiple Aeva FMCW lidars, provided as one sensor stream (e.g. the 7 Aevas of TruckDrive)."""


class LidarFeature(SerialIntEnum):
    """Enumeration of common Lidar point cloud features"""

    IDS = 0
    """Point IDs feature index."""

    INTENSITY = 1
    """Intensity feature index."""

    CHANNEL = 2
    """Ring feature index."""

    TIMESTAMPS = 3
    """Timestamp feature index."""

    RANGE = 4
    """Range feature index."""

    ELONGATION = 5
    """Elongation feature index."""

    SEMANTIC = 6
    """Per-point semantic class feature index. The raw, dataset-native class id (see the
    dataset's ``LidarSegmentationLabel`` enum in ``py123d.parser.lidar_segmentation_registry``)."""

    INSTANCE = 7
    """Per-point instance id feature index, for panoptic segmentation. 0 means no instance."""

    COLUMN = 8
    """Column (firing) index of the point within its beam, for lidars that report one (e.g. the PhysicalAI
    ``model_element``). Together with :attr:`CHANNEL` it places the point on the sensor's beam-column grid."""


LIDAR_FEATURE_DTYPES: Dict[LidarFeature, Type] = {
    LidarFeature.IDS: np.uint8,
    LidarFeature.INTENSITY: np.uint8,
    LidarFeature.CHANNEL: np.uint8,
    LidarFeature.TIMESTAMPS: np.int64,
    LidarFeature.RANGE: np.float32,
    LidarFeature.ELONGATION: np.float32,
    LidarFeature.SEMANTIC: np.uint8,
    LidarFeature.INSTANCE: np.uint16,
    LidarFeature.COLUMN: np.uint16,
}


class LidarPointsPosedAt(SerialIntEnum):
    """The moment whose ego pose a log stores the points of a Lidar sweep in: each point lies in the IMU frame at the
    ego pose of that moment."""

    SYNC_EGO_STATE = 0
    """All points of a sweep at the pose of the ego state on the sweep's sync row (the sweep is motion compensated
    to that pose; KITTI-360 gives it uncompensated and it is taken as it is)."""

    POINT_TIME = 1
    """Each point at the pose at its own capture time (:attr:`LidarFeature.TIMESTAMPS`)."""

    SWEEP_START = 2
    """All points of a sweep at the pose at the sweep's start (:attr:`Lidar.timestamp_start`), whatever ego state its
    sync row holds (AV2, nuPlan)."""

    SWEEP_END = 3
    """All points of a sweep at the pose at the sweep's end (:attr:`Lidar.timestamp_end`), whatever ego state its sync
    row holds (nuScenes)."""


class LidarMetadata(BaseModalityMetadata):
    """Metadata for Lidar sensor, static for a given sensor."""

    __slots__ = (
        "_lidar_name",
        "_lidar_id",
        "_lidar_to_imu_se3",
        "_segmentation_label_class",
        "_has_arrival_time",
        "_points_posed_at",
        "_sweep_period_us",
        "_extrinsic_is_known",
    )

    def __init__(
        self,
        lidar_name: str,
        lidar_id: LidarID,
        lidar_to_imu_se3: PoseSE3 = PoseSE3.identity(),
        segmentation_label_class: Optional[Type[LidarSegmentationLabel]] = None,
        has_arrival_time: bool = False,
        points_posed_at: Optional[LidarPointsPosedAt] = None,
        sweep_period_us: Optional[int] = None,
        extrinsic_is_known: bool = True,
    ):
        """Initialize Lidar metadata.

        :param lidar_name: The name of the Lidar sensor from the dataset.
        :param lidar_id: The ID of the Lidar sensor.
        :param lidar_to_imu_se3: The extrinsic pose of the Lidar sensor relative to the IMU
        :param segmentation_label_class: The dataset-specific :class:`LidarSegmentationLabel` enum
            describing the per-point :attr:`LidarFeature.SEMANTIC` class ids, if this sensor is
            segmentation-annotated. ``None`` if the sensor has no semantic labels.
        :param has_arrival_time: Whether the log stores the time each measurement was received
            (see :attr:`~py123d.datatypes.BaseModality.arrival_timestamp`) in the column
            ``<modality_key>.arrival_us``. Logs written without it leave it False and have no
            such column.
        :param points_posed_at: The moment whose ego pose the log stores the points of a sweep in (see
            :class:`LidarPointsPosedAt`). None: not stated (logs written before this field);
            :mod:`py123d.api.scene.arrow.lidar_sweeps` then goes by the dataset.
        :param sweep_period_us: The sensor's nominal time from one sweep to the next, for logs that keep only some of
            its sweeps (ZOD Frames), so that it cannot be read off the sweep times. None: not stated.
        :param extrinsic_is_known: False when the dataset does not publish the sensor's extrinsic, and
            ``lidar_to_imu_se3`` is a stand-in (nuPlan and nuReasoning: identity, their points are given in the IMU
            frame; the side Lidars of ZOD: the roof Lidar's, in whose frame their points are given).
        """
        self._lidar_name = lidar_name
        self._lidar_id = lidar_id
        self._lidar_to_imu_se3 = lidar_to_imu_se3
        self._segmentation_label_class = segmentation_label_class
        self._has_arrival_time = has_arrival_time
        self._points_posed_at = points_posed_at
        self._sweep_period_us = sweep_period_us
        self._extrinsic_is_known = extrinsic_is_known

    @property
    def lidar_name(self) -> str:
        """The name of the Lidar sensor from the dataset."""
        return self._lidar_name

    @property
    def lidar_id(self) -> LidarID:
        """The ID of the Lidar sensor."""
        return self._lidar_id

    @property
    def lidar_to_imu_se3(self) -> PoseSE3:
        """The extrinsic :class:`~py123d.geometry.PoseSE3` of the Lidar sensor, relative to the IMU frame."""
        return self._lidar_to_imu_se3

    @property
    def segmentation_label_class(self) -> Optional[Type[LidarSegmentationLabel]]:
        """The :class:`LidarSegmentationLabel` enum for this sensor's per-point semantic ids, if any."""
        return self._segmentation_label_class

    @property
    def has_arrival_time(self) -> bool:
        """Whether the log stores the time each measurement was received."""
        return self._has_arrival_time

    @property
    def points_posed_at(self) -> Optional[LidarPointsPosedAt]:
        """The moment whose ego pose the points of a sweep are stored in, if stated."""
        return self._points_posed_at

    @property
    def sweep_period_us(self) -> Optional[int]:
        """The sensor's nominal time from one sweep to the next, if stated."""
        return self._sweep_period_us

    @property
    def extrinsic_is_known(self) -> bool:
        """False when ``lidar_to_imu_se3`` is a stand-in for an extrinsic the dataset does not publish."""
        return self._extrinsic_is_known

    @property
    def modality_type(self) -> ModalityType:
        return ModalityType.LIDAR

    @property
    def modality_id(self) -> Optional[Union[str, SerialIntEnum]]:
        return self._lidar_id

    @classmethod
    def from_dict(cls, data_dict: dict) -> LidarMetadata:
        """Construct the Lidar metadata from a dictionary.

        :param data_dict: A dictionary containing Lidar metadata.
        :raises ValueError: If the dictionary is missing required fields or contains invalid data.
        :return: An instance of LidarMetadata.
        """
        # Backward-compatible: logs written before semantic lidar existed have no taxonomy.
        segmentation_label_class = None
        qualified_name = data_dict.get("segmentation_label_class")
        if qualified_name is not None:
            segmentation_label_class = resolve_lidar_segmentation_label_class(qualified_name)
        points_posed_at = data_dict.get("points_posed_at")
        return LidarMetadata(
            lidar_name=data_dict["lidar_name"],
            lidar_id=LidarID(data_dict["lidar_id"]),
            lidar_to_imu_se3=PoseSE3.from_list(data_dict["lidar_to_imu_se3"]),
            segmentation_label_class=segmentation_label_class,
            has_arrival_time=data_dict.get("has_arrival_time", False),
            points_posed_at=None if points_posed_at is None else LidarPointsPosedAt.from_arbitrary(points_posed_at),
            sweep_period_us=data_dict.get("sweep_period_us"),
            extrinsic_is_known=data_dict.get("extrinsic_is_known", True),
        )

    def to_dict(self) -> Dict[str, Any]:
        """Convert the Lidar metadata to a dictionary.

        :return: A dictionary representation of the Lidar metadata.
        """
        segmentation_label_class = None
        if self._segmentation_label_class is not None:
            segmentation_label_class = (
                f"{self._segmentation_label_class.__module__}.{self._segmentation_label_class.__qualname__}"
            )
        data_dict = {
            "lidar_name": self.lidar_name,
            "lidar_id": int(self.lidar_id),
            "lidar_to_imu_se3": self.lidar_to_imu_se3.tolist(),
            "segmentation_label_class": segmentation_label_class,
        }
        # Only written when set, so the metadata of a log without arrival times is unchanged.
        if self._has_arrival_time:
            data_dict["has_arrival_time"] = True
        if self._points_posed_at is not None:
            data_dict["points_posed_at"] = self._points_posed_at.serialize()
        if self._sweep_period_us is not None:
            data_dict["sweep_period_us"] = self._sweep_period_us
        if not self._extrinsic_is_known:
            data_dict["extrinsic_is_known"] = False
        return data_dict


class LidarMergedMetadata(BaseModalityMetadata, Mapping[LidarID, LidarMetadata]):
    __slots__ = ("_lidar_metadata_dict",)

    def __init__(self, lidar_metadata_dict: Dict[LidarID, LidarMetadata]):
        self._lidar_metadata_dict = lidar_metadata_dict

    def __getitem__(self, key: LidarID) -> LidarMetadata:
        return self._lidar_metadata_dict[key]

    def __iter__(self) -> Iterator[LidarID]:
        return iter(self._lidar_metadata_dict)

    def __len__(self) -> int:
        return len(self._lidar_metadata_dict)

    @property
    def modality_type(self) -> ModalityType:
        return ModalityType.LIDAR

    @property
    def modality_id(self) -> Optional[Union[str, SerialIntEnum]]:
        return LidarID.LIDAR_MERGED

    @property
    def lidar_metadatas(self) -> Dict[LidarID, LidarMetadata]:
        """Returns the dictionary of per-lidar metadata contained in this merged metadata."""
        return self._lidar_metadata_dict

    @property
    def has_arrival_time(self) -> bool:
        """Whether every contained lidar stores arrival times. A merged row then carries the latest
        of them, the time at which the whole merged sweep had been received."""
        return len(self._lidar_metadata_dict) > 0 and all(
            metadata.has_arrival_time for metadata in self._lidar_metadata_dict.values()
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the metadata instance to a plain Python dictionary.

        :return: A dictionary representation using only default Python types.
        """
        return {str(int(lid)): meta.to_dict() for lid, meta in self._lidar_metadata_dict.items()}

    @classmethod
    def from_dict(cls, data_dict: Dict[str, Any]) -> LidarMergedMetadata:
        """Construct a metadata instance from a plain Python dictionary.

        :param data_dict: A dictionary containing the metadata fields.
        :return: A metadata instance.
        """
        return LidarMergedMetadata(
            lidar_metadata_dict={LidarID(int(k)): LidarMetadata.from_dict(v) for k, v in data_dict.items()}
        )


class Lidar(BaseModality):
    """Data structure for Lidar point cloud data and associated metadata."""

    __slots__ = (
        "_timestamp",
        "_timestamp_end",
        "_metadata",
        "_point_cloud_3d",
        "_point_cloud_features",
        "_arrival_timestamp",
    )

    def __init__(
        self,
        timestamp: Timestamp,
        timestamp_end: Timestamp,
        metadata: Union[LidarMetadata, LidarMergedMetadata],
        point_cloud_3d: npt.NDArray[np.float32],
        point_cloud_features: Optional[Dict[str, npt.NDArray]] = None,
        arrival_timestamp: Optional[Timestamp] = None,
    ) -> None:
        """Initialize Lidar data structure.

        :param metadata: Lidar metadata.
        :param point_cloud_3d: Lidar point cloud as an Nx3 numpy array, where N is the number of points, \
            and the (x, y, z), indexed by :class:`~py123d.geometry.Point3DIndex`.
        :param point_cloud_features: Optional dictionary of point cloud features.
        :param arrival_timestamp: Optional time the recording system received the measurement
            (see :attr:`~py123d.datatypes.BaseModality.arrival_timestamp`).
        """
        self._timestamp = timestamp
        self._timestamp_end = timestamp_end
        self._metadata = metadata
        self._point_cloud_3d = point_cloud_3d
        self._point_cloud_features = point_cloud_features
        self._arrival_timestamp = arrival_timestamp

    @property
    def lidar_metadatas(self) -> Dict[LidarID, LidarMetadata]:
        """Returns the dictionary of per-lidar metadata contained in this Lidar's metadata.

        If the metadata is a :class:`LidarMergedMetadata`, returns its internal dictionary.
        If the metadata is a single :class:`LidarMetadata`, returns a dictionary with one entry.
        """
        lidar_metadatas = {}
        if isinstance(self._metadata, LidarMergedMetadata):
            lidar_metadatas = self._metadata.lidar_metadatas
        else:
            lidar_metadatas = {self._metadata.lidar_id: self._metadata}
        return lidar_metadatas

    @property
    def is_merged(self) -> bool:
        """Returns True if this Lidar contains merged data from multiple lidars, False if it contains data from a single lidar."""
        return isinstance(self._metadata, LidarMergedMetadata)

    @property
    def metadata(self) -> Union[LidarMetadata, LidarMergedMetadata]:
        """The :class:`LidarMetadata` associated with this Lidar recording."""
        return self._metadata

    @property
    def arrival_timestamp(self) -> Optional[Timestamp]:
        """The time the recording system received this measurement, if recorded."""
        return self._arrival_timestamp

    @property
    def timestamp(self) -> Timestamp:
        """The timestamp associated with this Lidar recording."""
        return self._timestamp

    @property
    def timestamp_start(self) -> Timestamp:
        """Alias for the timestamp associated with this Lidar recording."""
        return self._timestamp

    @property
    def timestamp_end(self) -> Timestamp:
        """The end timestamp associated with this Lidar recording."""
        return self._timestamp_end

    @property
    def point_cloud_3d(self) -> npt.NDArray[np.float32]:
        """Lidar point cloud as an Nx3 numpy array, where N is the number of points, \
            and the (x, y, z), indexed by :class:`~py123d.geometry.Point3DIndex`
        """
        return self._point_cloud_3d

    @property
    def point_cloud_features(self) -> Optional[Dict[str, npt.NDArray]]:
        """The point cloud features as a dictionary of numpy arrays."""
        return self._point_cloud_features

    @property
    def xyz(self) -> npt.NDArray[np.float32]:
        """The point cloud as an Nx3 array of x, y, z coordinates."""
        return self._point_cloud_3d

    @property
    def xy(self) -> npt.NDArray[np.float32]:
        """The point cloud as an Nx2 array of x, y coordinates."""
        return self._point_cloud_3d[..., Point3DIndex.XY]  # type: ignore

    @property
    def ids(self) -> Optional[npt.NDArray[np.uint8]]:
        """The point cloud as an Nx1 array of point IDs, if available."""
        ids: Optional[npt.NDArray[np.uint8]] = None
        key = LidarFeature.IDS.serialize()
        if self._point_cloud_features is not None and key in self._point_cloud_features:
            ids = self._point_cloud_features[key].astype(np.uint8)  # type: ignore
        return ids

    @property
    def intensity(self) -> Optional[npt.NDArray[np.uint8]]:
        """The point cloud as an Nx1 array of intensity values, if available."""
        intensity: Optional[npt.NDArray[np.uint8]] = None
        key = LidarFeature.INTENSITY.serialize()
        if self._point_cloud_features is not None and key in self._point_cloud_features:
            intensity = self._point_cloud_features[key].astype(np.uint8)  # type: ignore
        return intensity

    @property
    def channel(self) -> Optional[npt.NDArray[np.uint8]]:
        """The point cloud as an Nx1 array of channel/ring values, if available."""
        channel: Optional[npt.NDArray[np.uint8]] = None
        key = LidarFeature.CHANNEL.serialize()
        if self._point_cloud_features is not None and key in self._point_cloud_features:
            channel = self._point_cloud_features[key].astype(np.uint8)  # type: ignore
        return channel

    @property
    def timestamps(self) -> Optional[npt.NDArray[np.int64]]:
        """The point cloud as an Nx1 array of timestamps in microseconds, if available."""
        timestamp: Optional[npt.NDArray[np.int64]] = None
        key = LidarFeature.TIMESTAMPS.serialize()
        if self._point_cloud_features is not None and key in self._point_cloud_features:
            timestamp = self._point_cloud_features[key].astype(np.int64)  # type: ignore
        return timestamp

    @property
    def range(self) -> Optional[npt.NDArray[np.float32]]:
        """The point cloud as an Nx1 array of range values, if available."""
        range: Optional[npt.NDArray[np.float32]] = None
        key = LidarFeature.RANGE.serialize()
        if self._point_cloud_features is not None and key in self._point_cloud_features:
            range = self._point_cloud_features[key].astype(np.float32)  # type: ignore
        return range

    @property
    def elongation(self) -> Optional[npt.NDArray[np.float32]]:
        """The point cloud as an Nx1 array of elongation values, if available."""
        elongation: Optional[npt.NDArray[np.float32]] = None
        key = LidarFeature.ELONGATION.serialize()
        if self._point_cloud_features is not None and key in self._point_cloud_features:
            elongation = self._point_cloud_features[key].astype(np.float32)  # type: ignore
        return elongation

    @property
    def semantic(self) -> Optional[npt.NDArray[np.uint8]]:
        """The point cloud as an Nx1 array of per-point semantic class ids, if available.

        The values are the raw, dataset-native class ids. Use the dataset's
        ``LidarSegmentationLabel`` enum (see :mod:`py123d.parser.lidar_segmentation_registry`)
        to resolve names or map to the unified taxonomy.
        """
        semantic: Optional[npt.NDArray[np.uint8]] = None
        key = LidarFeature.SEMANTIC.serialize()
        if self._point_cloud_features is not None and key in self._point_cloud_features:
            semantic = self._point_cloud_features[key].astype(np.uint8)  # type: ignore
        return semantic

    @property
    def instance(self) -> Optional[npt.NDArray[np.uint16]]:
        """The point cloud as an Nx1 array of per-point instance ids (panoptic), if available."""
        instance: Optional[npt.NDArray[np.uint16]] = None
        key = LidarFeature.INSTANCE.serialize()
        if self._point_cloud_features is not None and key in self._point_cloud_features:
            instance = self._point_cloud_features[key].astype(np.uint16)  # type: ignore
        return instance


def get_merged_lidar(lidars: List[Lidar]) -> Optional[Lidar]:
    """Merges multiple Lidar objects into a single Lidar object with concatenated point clouds and features."""

    lidar_merged: Optional[Lidar] = None

    if len(lidars) >= 1:
        lidar_metadatas: Dict[LidarID, LidarMetadata] = {}
        for lidar in lidars:
            lidar_metadatas.update(lidar.lidar_metadatas)

        # Use earliest start timestamp and latest end timestamp from the individual lidars
        timestamp = min(lidars, key=lambda l: l.timestamp.time_us).timestamp
        timestamp_end = max(lidars, key=lambda l: l.timestamp_end.time_us).timestamp_end

        # The merged sweep is complete when its last part has arrived; unknown if any part lacks a time.
        known_arrivals = [lidar.arrival_timestamp.time_us for lidar in lidars if lidar.arrival_timestamp is not None]
        arrival_timestamp = Timestamp.from_us(max(known_arrivals)) if len(known_arrivals) == len(lidars) else None

        point_cloud_3d = np.concatenate([lidar.point_cloud_3d for lidar in lidars], axis=0)
        point_cloud_features_list: Dict[str, List[np.ndarray]] = {}
        for lidar in lidars:
            if lidar.point_cloud_features is not None:
                for feature_name, feature_values in lidar.point_cloud_features.items():
                    if feature_name not in point_cloud_features_list:
                        point_cloud_features_list[feature_name] = []
                    point_cloud_features_list[feature_name].append(feature_values)

        point_cloud_features = {
            feature_name: np.concatenate(features_list, axis=0)
            for feature_name, features_list in point_cloud_features_list.items()
        }
        lidar_merged = Lidar(
            timestamp=timestamp,
            timestamp_end=timestamp_end,
            metadata=LidarMergedMetadata(lidar_metadata_dict=lidar_metadatas),
            point_cloud_3d=point_cloud_3d,
            point_cloud_features=point_cloud_features,
            arrival_timestamp=arrival_timestamp,
        )

    return lidar_merged


def get_individual_lidar(lidar_merged: Optional[Lidar], lidar_id: LidarID) -> Optional[Lidar]:
    """Splits a merged Lidar object into an individual Lidar object for a specific LidarID."""
    assert lidar_id != LidarID.LIDAR_MERGED, "Cannot split merged lidar with LIDAR_MERGED ID"

    target_lidar: Optional[Lidar] = None

    if lidar_merged is not None:
        target_metadata = lidar_merged.lidar_metadatas.get(lidar_id, None)
        point_cloud_ids = lidar_merged.ids
        if target_metadata is not None and point_cloud_ids is not None:
            target_mask = point_cloud_ids == lidar_id.value
            target_point_cloud_3d = lidar_merged.point_cloud_3d[target_mask]
            target_point_cloud_features = {
                feature_name: feature_values[target_mask]
                for feature_name, feature_values in (lidar_merged.point_cloud_features or {}).items()
            }
            target_metadata = lidar_merged.lidar_metadatas[lidar_id]
            target_lidar = Lidar(
                timestamp=lidar_merged.timestamp,
                timestamp_end=lidar_merged.timestamp_end,
                metadata=target_metadata,
                point_cloud_3d=target_point_cloud_3d,
                point_cloud_features=target_point_cloud_features,
                arrival_timestamp=lidar_merged.arrival_timestamp,
            )

    return target_lidar
