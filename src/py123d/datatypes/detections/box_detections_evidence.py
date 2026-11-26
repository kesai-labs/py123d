"""Per-box evidence: what supports each box of a :class:`~py123d.datatypes.BoxDetectionsSE3` frame, and which cameras
see it.

Boxes made by tracking, auto-labelling or by hand often stand at times when no sensor showed the object: a tracker
fills gaps and holds parked objects, a labeller interpolates between key frames. A model trained on the boxes may
want only those a sensor supports (a detection head), or all of them (a bird's-eye-view target). This modality says,
per box and frame, how the box is supported.

**Layout.** One row per frame, keyed like the box detections: the frame time (``timestamp_us``, the time of the
matching :class:`~py123d.datatypes.BoxDetectionsSE3` frame) and, per box, the ``track_token`` of the box it describes.
Arrow file ``box_detections_evidence.arrow``, columns (``N`` boxes in the frame, ``C`` cameras of the metadata):

* ``timestamp_us``: int64, the frame time.
* ``track_token``: list<string> [N], the box's track token in the box detections frame of that time.
* ``flags``: list<uint32> [N], bit ``i`` set: flag ``metadata.flag_names[i]`` holds for the box.
* ``num_lidar_points``: list<int32> [N], LiDAR points inside the box at that time; null where not known.
* ``camera_visible``: list<list<bool>> [N][C], the camera ``metadata.camera_ids[c]`` sees the box: it is in the
  camera's view and not entirely hidden behind something else.
* ``camera_visible_fraction``: list<list<float32>> [N][C], the share of the box that camera sees, in [0, 1]; NaN
  where not known (out of view, not checked, or the source gives only ``camera_visible``).

**Flags.** The metadata names the flags, bit ``i`` for ``flag_names[i]`` (at most 32). The default names:

* ``lidar_detection``: a LiDAR (or LiDAR-camera) detector reported the object at that time.
* ``camera_detection``: a camera detector reported it in a camera frame near that time.
* ``lidar_points``: at least ``metadata.min_lidar_points`` LiDAR points lie inside the box at that time.

A box with none of these is supported only by its track (interpolated, extrapolated or held). A source that checks
only some of them lists only those, so an absent name means "not checked", not "no". Further flags may follow the
defaults, for example flags of the box's track (the same on every box of the track): readers find a flag by its name
(:meth:`BoxDetectionsEvidenceMetadata.flag_bit`), never by a fixed bit.
"""

from __future__ import annotations

from typing import Any, Dict, Iterator, List, Optional, Sequence, Union

import numpy as np
import numpy.typing as npt

from py123d.datatypes.modalities.base_modality import BaseModality, BaseModalityMetadata, ModalityType
from py123d.datatypes.sensors.base_camera import CameraID
from py123d.datatypes.time.timestamp import Timestamp

DEFAULT_BOX_EVIDENCE_FLAGS = ("lidar_detection", "camera_detection", "lidar_points")
"""The flag names of :class:`BoxDetectionsEvidenceMetadata` by default, bits 0, 1 and 2."""

MAX_BOX_EVIDENCE_FLAGS = 32


class BoxDetectionsEvidenceMetadata(BaseModalityMetadata):
    """Metadata of the box evidence modality: the names of the flag bits and the cameras of the visibility columns."""

    __slots__ = ("_flag_names", "_camera_ids", "_min_lidar_points")

    def __init__(
        self,
        flag_names: Sequence[str] = DEFAULT_BOX_EVIDENCE_FLAGS,
        camera_ids: Sequence[Union[str, CameraID]] = (),
        min_lidar_points: Optional[int] = None,
    ) -> None:
        """Initialize the metadata.

        :param flag_names: Name of bit ``i`` of ``flags`` at position ``i``; at most 32.
        :param camera_ids: The cameras of the per-camera visibility values, in column order (ids or their names).
        :param min_lidar_points: The number of LiDAR points inside a box from which ``lidar_points`` is set.
        """
        assert len(flag_names) <= MAX_BOX_EVIDENCE_FLAGS, (
            f"At most {MAX_BOX_EVIDENCE_FLAGS} flags, got {len(flag_names)}"
        )
        assert len(set(flag_names)) == len(flag_names), f"Flag names must be unique, got {list(flag_names)}"
        self._flag_names = list(flag_names)
        self._camera_ids = [CameraID.from_arbitrary(c) for c in camera_ids]
        self._min_lidar_points = min_lidar_points

    @property
    def modality_type(self) -> ModalityType:
        """The modality type, :attr:`ModalityType.BOX_DETECTIONS_EVIDENCE`."""
        return ModalityType.BOX_DETECTIONS_EVIDENCE

    @property
    def flag_names(self) -> List[str]:
        """The flag names, bit ``i`` for ``flag_names[i]``."""
        return self._flag_names

    @property
    def camera_ids(self) -> List[CameraID]:
        """The cameras of the per-camera visibility values, in column order."""
        return self._camera_ids

    @property
    def min_lidar_points(self) -> Optional[int]:
        """The number of LiDAR points inside a box from which the ``lidar_points`` flag is set, if known."""
        return self._min_lidar_points

    def flag_bit(self, name: str) -> int:
        """The bit of flag ``name`` (``1 << index``); raises ValueError for a flag the metadata does not name."""
        return 1 << self._flag_names.index(name)

    def camera_index(self, camera_id: Union[str, CameraID]) -> int:
        """The column of ``camera_id`` in the per-camera visibility values."""
        return self._camera_ids.index(CameraID.from_arbitrary(camera_id))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "flag_names": list(self._flag_names),
            "camera_ids": [c.serialize() for c in self._camera_ids],
            "min_lidar_points": self._min_lidar_points,
        }

    @classmethod
    def from_dict(cls, data_dict: Dict[str, Any]) -> BoxDetectionsEvidenceMetadata:
        return cls(
            flag_names=data_dict["flag_names"],
            camera_ids=data_dict["camera_ids"],
            min_lidar_points=data_dict["min_lidar_points"],
        )

    def __repr__(self) -> str:
        cameras = [c.serialize() for c in self._camera_ids]
        return (
            f"BoxDetectionsEvidenceMetadata(flag_names={self._flag_names}, camera_ids={cameras}, "
            f"min_lidar_points={self._min_lidar_points})"
        )


class BoxDetectionEvidence:
    """The evidence for one box at one frame time (see the module docstring for the meaning of each value)."""

    __slots__ = ("_track_token", "_flags", "_num_lidar_points", "_camera_visible", "_camera_visible_fraction")

    def __init__(
        self,
        track_token: str,
        flags: int,
        num_lidar_points: Optional[int] = None,
        camera_visible: Sequence[bool] = (),
        camera_visible_fraction: Optional[Sequence[float]] = None,
    ) -> None:
        """Initialize the evidence of a box.

        :param track_token: The track token of the box in the box detections frame of the same time.
        :param flags: The flag bits, named by :attr:`BoxDetectionsEvidenceMetadata.flag_names`.
        :param num_lidar_points: LiDAR points inside the box, None if not known.
        :param camera_visible: Per camera of the metadata: the camera sees the box.
        :param camera_visible_fraction: Per camera of the metadata: the share of the box it sees, NaN where not
            known; None: not known for any camera.
        """
        self._track_token = track_token
        self._flags = int(flags)
        self._num_lidar_points = num_lidar_points
        self._camera_visible = np.asarray(camera_visible, dtype=np.bool_)
        if camera_visible_fraction is None:
            self._camera_visible_fraction = np.full(len(self._camera_visible), np.nan, dtype=np.float32)
        else:
            self._camera_visible_fraction = np.asarray(camera_visible_fraction, dtype=np.float32)
        assert self._camera_visible.shape == self._camera_visible_fraction.shape, (
            f"camera_visible {self._camera_visible.shape} and camera_visible_fraction "
            f"{self._camera_visible_fraction.shape} must have one value per camera"
        )

    @property
    def track_token(self) -> str:
        """The track token of the box this evidence describes."""
        return self._track_token

    @property
    def flags(self) -> int:
        """The flag bits, named by :attr:`BoxDetectionsEvidenceMetadata.flag_names`."""
        return self._flags

    @property
    def num_lidar_points(self) -> Optional[int]:
        """LiDAR points inside the box, None if not known."""
        return self._num_lidar_points

    @property
    def camera_visible(self) -> npt.NDArray[np.bool_]:
        """``[C]``: the camera sees the box, per camera of the metadata."""
        return self._camera_visible

    @property
    def camera_visible_fraction(self) -> npt.NDArray[np.float32]:
        """``[C]``: the share of the box the camera sees, NaN where not known, per camera of the metadata."""
        return self._camera_visible_fraction


class BoxDetectionsEvidence(BaseModality):
    """The evidence for the boxes of one box detections frame (see the module docstring)."""

    __slots__ = ("_box_evidences", "_timestamp", "_metadata")

    def __init__(
        self,
        box_evidences: List[BoxDetectionEvidence],
        timestamp: Timestamp,
        metadata: BoxDetectionsEvidenceMetadata,
    ) -> None:
        """Initialize the evidence of a frame.

        :param box_evidences: One :class:`BoxDetectionEvidence` per box of the frame.
        :param timestamp: The time of the box detections frame.
        :param metadata: The :class:`BoxDetectionsEvidenceMetadata` naming the flags and cameras.
        """
        self._box_evidences = box_evidences
        self._timestamp = timestamp
        self._metadata = metadata

    @property
    def box_evidences(self) -> List[BoxDetectionEvidence]:
        """The evidence per box."""
        return self._box_evidences

    @property
    def timestamp(self) -> Timestamp:
        """The time of the box detections frame."""
        return self._timestamp

    @property
    def metadata(self) -> BoxDetectionsEvidenceMetadata:
        """The metadata naming the flags and cameras."""
        return self._metadata

    def __getitem__(self, index: int) -> BoxDetectionEvidence:
        return self._box_evidences[index]

    def __len__(self) -> int:
        return len(self._box_evidences)

    def __iter__(self) -> Iterator[BoxDetectionEvidence]:
        return iter(self._box_evidences)

    def get_by_track_token(self, track_token: str) -> Optional[BoxDetectionEvidence]:
        """The evidence of the box with ``track_token``, None if the frame has none."""
        for evidence in self._box_evidences:
            if evidence.track_token == track_token:
                return evidence
        return None

    def flag(self, name: str) -> npt.NDArray[np.bool_]:
        """``[N]``: flag ``name`` per box."""
        bit = self._metadata.flag_bit(name)
        return np.array([bool(e.flags & bit) for e in self._box_evidences], dtype=np.bool_)

    def camera_visible(self, camera_id: Union[str, CameraID]) -> npt.NDArray[np.bool_]:
        """``[N]``: ``camera_id`` sees the box, per box."""
        index = self._metadata.camera_index(camera_id)
        return np.array([e.camera_visible[index] for e in self._box_evidences], dtype=np.bool_)
