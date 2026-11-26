"""Arrow writer and reader of the box evidence modality (:mod:`py123d.datatypes.detections.box_detections_evidence`,
whose docstring describes the columns)."""

from pathlib import Path
from typing import Any, List, Literal, Optional

import pyarrow as pa

from py123d.api.scene.arrow.modalities.arrow_base import ArrowBaseModalityReader, ArrowBaseModalityWriter
from py123d.api.scene.arrow.modalities.utils import all_columns_in_schema
from py123d.api.utils.arrow_metadata_utils import add_metadata_to_arrow_schema
from py123d.datatypes.detections.box_detections_evidence import (
    BoxDetectionEvidence,
    BoxDetectionsEvidence,
    BoxDetectionsEvidenceMetadata,
)
from py123d.datatypes.modalities.base_modality import BaseModality, BaseModalityMetadata
from py123d.datatypes.time.timestamp import Timestamp

COLUMNS = ("timestamp_us", "track_token", "flags", "num_lidar_points", "camera_visible", "camera_visible_fraction")

# ------------------------------------------------------------------------------------------------------------------
# Writer
# ------------------------------------------------------------------------------------------------------------------


class ArrowBoxDetectionsEvidenceWriter(ArrowBaseModalityWriter):
    def __init__(
        self,
        log_dir: Path,
        metadata: BoxDetectionsEvidenceMetadata,
        ipc_compression: Optional[Literal["lz4", "zstd"]] = None,
        ipc_compression_level: Optional[int] = None,
    ) -> None:
        assert isinstance(metadata, BoxDetectionsEvidenceMetadata), (
            f"Expected BoxDetectionsEvidenceMetadata, got {type(metadata)}"
        )
        self._modality_metadata = metadata
        self._modality_key = metadata.modality_key

        key = self._modality_key
        schema = pa.schema(
            [
                (f"{key}.timestamp_us", pa.int64()),
                (f"{key}.track_token", pa.list_(pa.string())),
                (f"{key}.flags", pa.list_(pa.uint32())),
                (f"{key}.num_lidar_points", pa.list_(pa.int32())),
                (f"{key}.camera_visible", pa.list_(pa.list_(pa.bool_()))),
                (f"{key}.camera_visible_fraction", pa.list_(pa.list_(pa.float32()))),
            ]
        )
        schema = add_metadata_to_arrow_schema(schema, metadata)
        super().__init__(
            file_path=log_dir / f"{key}.arrow",
            schema=schema,
            ipc_compression=ipc_compression,
            ipc_compression_level=ipc_compression_level,
            max_batch_size=1000,
        )

    def write_modality(self, modality: BaseModality) -> None:
        assert isinstance(modality, BoxDetectionsEvidence), f"Expected BoxDetectionsEvidence, got {type(modality)}"
        num_cameras = len(self._modality_metadata.camera_ids)
        for evidence in modality:
            assert len(evidence.camera_visible) == num_cameras, (
                f"Box {evidence.track_token}: {len(evidence.camera_visible)} camera values, metadata has {num_cameras}"
            )
        key = self._modality_key
        self.write_batch(
            {
                f"{key}.timestamp_us": [modality.timestamp.time_us],
                f"{key}.track_token": [[e.track_token for e in modality]],
                f"{key}.flags": [[e.flags for e in modality]],
                f"{key}.num_lidar_points": [[e.num_lidar_points for e in modality]],
                f"{key}.camera_visible": [[e.camera_visible.tolist() for e in modality]],
                f"{key}.camera_visible_fraction": [[e.camera_visible_fraction.tolist() for e in modality]],
            }
        )


# ------------------------------------------------------------------------------------------------------------------
# Reader
# ------------------------------------------------------------------------------------------------------------------


class ArrowBoxDetectionsEvidenceReader(ArrowBaseModalityReader):
    """Stateless reader for box evidence from Arrow tables."""

    @staticmethod
    def read_at_index(
        index: int,
        table: pa.Table,
        metadata: BaseModalityMetadata,
        dataset: str,
        **kwargs,
    ) -> Optional[BoxDetectionsEvidence]:
        assert isinstance(metadata, BoxDetectionsEvidenceMetadata)
        key = metadata.modality_key
        if not all_columns_in_schema(table, [f"{key}.{c}" for c in COLUMNS]):
            return None
        row = {c: table[f"{key}.{c}"][index].as_py() for c in COLUMNS}
        box_evidences: List[BoxDetectionEvidence] = [
            BoxDetectionEvidence(token, flags, num_points, visible, fraction)
            for token, flags, num_points, visible, fraction in zip(
                row["track_token"],
                row["flags"],
                row["num_lidar_points"],
                row["camera_visible"],
                row["camera_visible_fraction"],
            )
        ]
        return BoxDetectionsEvidence(box_evidences, Timestamp.from_us(row["timestamp_us"]), metadata)

    @staticmethod
    def read_column_at_index(
        index: int,
        table: pa.Table,
        metadata: BaseModalityMetadata,
        column: str,
        dataset: str,
        deserialize: bool = False,
        **kwargs,
    ) -> Optional[Any]:
        """A single column at ``index``, as stored; with ``deserialize`` the timestamp as a Timestamp."""
        assert isinstance(metadata, BoxDetectionsEvidenceMetadata)
        full_column_name = f"{metadata.modality_key}.{column}"
        column_at_iteration: Optional[Any] = None
        if full_column_name in table.column_names:
            column_at_iteration = table[full_column_name][index].as_py()
            if deserialize and column == "timestamp_us":
                column_at_iteration = Timestamp.from_us(column_at_iteration)  # type: ignore
        return column_at_iteration
