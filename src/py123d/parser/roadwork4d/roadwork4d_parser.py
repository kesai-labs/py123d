"""ROADWork4D release reader adapter. Each snippet has its own local ENU frame."""

from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Iterator, Optional, Sequence

import numpy as np
import numpy.typing as npt
import yaml

from py123d.common.utils.dependencies import check_dependencies
from py123d.datatypes import (
    BoxDetectionAttributes,
    BoxDetectionSE3,
    BoxDetectionsSE3,
    BoxDetectionsSE3Metadata,
    CameraID,
    EgoStateSE3,
    EgoStateSE3Metadata,
    Lane,
    LaneType,
    LidarID,
    LidarMetadata,
    LogMetadata,
    MapMetadata,
    PinholeCameraMetadata,
    PinholeDistortion,
    PinholeIntrinsics,
    Timestamp,
)
from py123d.datatypes.modalities.base_modality import BaseModality
from py123d.geometry import BoundingBoxSE3, Polyline2D, PoseSE3
from py123d.geometry.utils.polyline_utils import offset_points_perpendicular
from py123d.parser.base_dataset_parser import (
    BaseDatasetParser,
    BaseLogParser,
    BaseMapParser,
    ModalitiesSync,
    ParsedCamera,
    ParsedLidar,
)
from py123d.parser.roadwork4d.roadwork4d_labels import ROADWork4DBoxDetectionLabel

check_dependencies(["reader", "conventions", "scripts.extract_images"], optional_name="roadwork4d")
import conventions as rw
from reader import FrameRecord, Snippet, snippet_city
from scripts.extract_images import extract_images


class ROADWork4DParser(BaseDatasetParser):
    """Discover mounted snippets or select an official scenario filter by name."""

    def __init__(
        self,
        roadwork4d_data_root: str,
        splits: Sequence[str] = ("roadwork4d_e2e",),
        scenario_filters_root: Optional[str] = None,
        scenario_filter: Optional[str] = None,
        snippet_names: Optional[Sequence[str]] = None,
        include_camera: bool = True,
        include_depth: bool = True,
        include_map: bool = True,
        start_time_s: float = 5.0,
        end_time_s: Optional[float] = 20.0,
    ) -> None:
        if not np.isfinite(start_time_s) or start_time_s < 0:
            raise ValueError("start_time_s must be finite and non-negative")
        if end_time_s is not None and (not np.isfinite(end_time_s) or end_time_s <= start_time_s):
            raise ValueError("end_time_s must be greater than start_time_s, or null for the end of the snippet")
        if not roadwork4d_data_root:
            raise ValueError("Set ROADWORK4D_DATA_ROOT to the release directory containing core/.")
        root = Path(roadwork4d_data_root)
        core = root / "core"
        if not core.is_dir():
            raise FileNotFoundError(f"Missing ROADWork4D core package at {core}")
        filters = Path(scenario_filters_root) if scenario_filters_root else root / "scenario_filters"

        def tokens(filter_name: str) -> set[str]:
            with (filters / f"{filter_name}.yaml").open() as f:
                return set(yaml.safe_load(f)["scenario_tokens"])

        e2e = tokens("roadwork4d_all")
        cl_train = tokens("roadwork4d_clean_train")
        evaluation = tokens("roadwork4d_clean_500")
        e2e_train = e2e - evaluation
        selections = {
            "roadwork4d_e2e": e2e,
            "roadwork4d_e2e_train": e2e_train,
            "roadwork4d_e2e_only_train": e2e_train - cl_train,
            "roadwork4d_cl": cl_train | evaluation,
            "roadwork4d_cl_train": cl_train,
            "roadwork4d_eval": evaluation,
            "roadwork4d_train": e2e_train,
            "roadwork4d_test": evaluation,
        }
        if not splits or set(splits) - selections.keys():
            raise ValueError(f"Unknown ROADWork4D splits: {splits}")
        names = set.union(*(selections[split] for split in splits))
        names.intersection_update(p.name for p in core.glob("*_snippet") if p.is_dir())
        if scenario_filter is not None:
            if Path(scenario_filter).name != scenario_filter:
                raise ValueError("Use a scenario filter name, e.g. roadwork4d_train_debug10")
            names.intersection_update(tokens(scenario_filter))
        if snippet_names is not None:
            unknown = set(snippet_names) - names
            if unknown:
                raise ValueError(f"Snippets missing from {core} or outside selected splits/filter: {sorted(unknown)}")
            names = set(snippet_names)
        if not names:
            raise ValueError(f"No ROADWork4D snippets selected under {core} for {splits}")

        self._logs = []
        for name in sorted(names):
            if name in evaluation:
                split = "roadwork4d_eval"
            elif name in cl_train:
                split = "roadwork4d_cl_train"
            else:
                split = "roadwork4d_e2e_only_train"
            self._logs.append(
                ROADWork4DLogParser(
                    root, name, split, include_camera, include_depth, include_map, start_time_s, end_time_s
                )
            )

    def get_log_parsers(self) -> list[BaseLogParser]:
        return list(self._logs)

    def get_map_parsers(self) -> list[BaseMapParser]:
        return [ROADWork4DMapParser(log.root, log.name, log.split) for log in self._logs if log.include_map]


@dataclass(frozen=True)
class ROADWork4DMapParser(BaseMapParser):
    root: Path
    name: str
    split: str

    def get_map_metadata(self) -> MapMetadata:
        return MapMetadata(
            dataset="roadwork4d",
            location=snippet_city(self.name),
            map_has_z=False,
            map_is_per_log=True,
            split=self.split,
            log_name=self.name,
        )

    def iter_map_objects(self) -> Iterator[Lane]:
        with (self.root / "core" / self.name / "lanes.json").open() as f:
            data = json.load(f)
        # The release derives parallel lanes from OSM with a nominal lane width.
        # Use that same width to construct the boundaries required by the Lane API.
        half_width = float(data["meta"]["lane_width_m"]) / 2
        for lane in data["lanes"]:
            xy = np.asarray(lane["centerline_enu"], dtype=np.float64)
            if len(xy) < 2:
                continue
            xy = xy[np.r_[True, np.any(np.diff(xy, axis=0) != 0, axis=1)]]
            if len(xy) < 2:
                continue
            yield Lane(
                object_id=lane["id"],
                lane_type=LaneType.UNDEFINED,
                centerline=Polyline2D.from_array(xy),
                left_boundary=Polyline2D.from_array(offset_points_perpendicular(xy, half_width)),
                right_boundary=Polyline2D.from_array(offset_points_perpendicular(xy, -half_width)),
            )


@contextmanager
def _camera_directory(root: Path, name: str, frames: Sequence[FrameRecord], enabled: bool) -> Iterator[Optional[Path]]:
    """Prefer persistent raw JPEGs. Decode an MP4 into a worker-local temporary directory otherwise."""
    if not enabled:
        yield None
        return
    image_dir = root / "images" / name
    if image_dir.is_dir() and all((image_dir / f.image_name).is_file() for f in frames):
        yield image_dir
        return
    with TemporaryDirectory(prefix="py123d-roadwork4d-") as tmp:
        directory = Path(tmp)
        extract_images(name, root, directory)
        yield directory


@dataclass(frozen=True)
class ROADWork4DLogParser(BaseLogParser):
    root: Path
    name: str
    split: str
    include_camera: bool
    include_depth: bool
    include_map: bool
    start_time_s: float = 5.0
    end_time_s: Optional[float] = 20.0

    def get_log_metadata(self) -> LogMetadata:
        map_metadata = (
            ROADWork4DMapParser(self.root, self.name, self.split).get_map_metadata() if self.include_map else None
        )
        return LogMetadata("roadwork4d", self.split, self.name, snippet_city(self.name), map_metadata)

    def iter_modalities_sync(self) -> Iterator[ModalitiesSync]:
        snippet = Snippet.load(self.root, self.name)
        ego = snippet.ego_vehicle
        # The release vehicle pose is centred at the camera mount, with ISO axes.
        ego_metadata = EgoStateSE3Metadata(
            vehicle_name="Honda Civic",
            width=ego.width_m,
            length=ego.length_m,
            height=ego.height_m,
            wheel_base=ego.wheelbase_m,
            center_to_imu_se3=PoseSE3(
                ego.front_bumper_offset_m - ego.length_m / 2, 0, ego.height_m / 2 - ego.camera_height_m, 1, 0, 0, 0
            ),
            rear_axle_to_imu_se3=PoseSE3(-ego.wheelbase_m / 2, 0, -ego.camera_height_m, 1, 0, 0, 0),
        )
        box_metadata = BoxDetectionsSE3Metadata(ROADWork4DBoxDetectionLabel)
        labels = {cat.name: ROADWork4DBoxDetectionLabel(cat.id) for cat in snippet.categories}
        ecef_to_enu = rw.ecef_to_enu_rotation_matrix(*snippet.projection_origin)
        width, height = snippet.image_size
        k = snippet.K
        camera_metadata = PinholeCameraMetadata(
            camera_name="dashcam",
            camera_id=CameraID.PCAM_F0,
            width=width,
            height=height,
            intrinsics=PinholeIntrinsics.from_camera_matrix(k),
            distortion=PinholeDistortion(snippet.k1, 0, 0, 0, 0),
            is_undistorted=False,
            camera_to_imu_se3=PoseSE3.from_R_t(rw.M_VEHICLE_FROM_CAMERA.T, np.zeros(3)),
        )
        lidar_metadata = LidarMetadata("depth_pseudo_lidar", LidarID.LIDAR_FRONT)
        normalized_k = [k[0, 0] / width, k[1, 1] / height, k[0, 2] / width, k[1, 2] / height]
        depth_path = Path("depth") / self.name / "depth.h5"
        if self.include_depth and not (self.root / depth_path).is_file():
            raise FileNotFoundError(f"Missing {self.root / depth_path}. Disable include_depth for core-only data.")

        frames = snippet.frames()
        # The release's ENU z is signed distance to a fitted road plane. Applying
        # that independently to each object distorts camera-to-box distances.
        # Anchor the first pose at its released XYZ and transform every ECEF offset rigidly.
        anchor_ecef = frames[0].pose_ecef[:3, 3]
        anchor_enu = frames[0].pose_enu_vehicle[:3, 3]

        def local_position(ecef: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
            return anchor_enu + ecef_to_enu @ (ecef - anchor_ecef)

        rollout = [
            frame
            for frame in frames
            if frame.timestamp_s >= self.start_time_s
            and (self.end_time_s is None or frame.timestamp_s < self.end_time_s)
        ]
        if not rollout:
            raise ValueError(f"{self.name}: no frames in the requested rollout window")
        with _camera_directory(self.root, self.name, rollout, self.include_camera) as image_dir:
            for frame in rollout:
                timestamp = Timestamp.from_us(round(frame.timestamp_s * 1e6))
                pose = PoseSE3.from_R_t(
                    ecef_to_enu @ frame.pose_ecef[:3, :3] @ rw.M_VEHICLE_FROM_CAMERA,
                    local_position(frame.pose_ecef[:3, 3]),
                )
                boxes = []
                for box in snippet.boxes_at(frame.frame_id):
                    rotation = ecef_to_enu @ rw.quat_wxyz_to_rotmat(box.rotation_wxyz)
                    center = PoseSE3.from_R_t(rotation, local_position(box.translation_ecef))
                    boxes.append(
                        BoxDetectionSE3(
                            BoxDetectionAttributes(labels[box.category], f"{self.name}/{box.instance_id}"),
                            BoundingBoxSE3(center, *box.size_lwh),
                        )
                    )
                modalities: list[BaseModality] = [
                    EgoStateSE3.from_imu(pose, ego_metadata, timestamp),
                    BoxDetectionsSE3(boxes, timestamp, box_metadata),
                ]
                if image_dir is not None:
                    image = image_dir / frame.image_name
                    if image_dir == self.root / "images" / self.name:
                        camera = ParsedCamera(camera_metadata, timestamp, None, self.root, image.relative_to(self.root))
                    else:
                        camera = ParsedCamera(camera_metadata, timestamp, None, byte_string=image.read_bytes())
                    modalities.append(camera)
                if self.include_depth:
                    modalities.append(
                        ParsedLidar(
                            lidar_metadata,
                            timestamp,
                            timestamp,
                            self.root,
                            depth_path,
                            load_kwargs={"frame_id": frame.frame_id, "normalized_intrinsics": normalized_k},
                        )
                    )
                yield ModalitiesSync(timestamp, modalities)
