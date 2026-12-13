"""Parser for the ROADWork4D release. Each snippet has its own local ENU frame."""

from __future__ import annotations

import json
from contextlib import ExitStack, closing
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional, Sequence

import numpy as np
import numpy.typing as npt
import yaml
from pyproj import Transformer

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
    LidarModel,
    LidarScanPattern,
    LogMetadata,
    MapMetadata,
    PinholeCameraMetadata,
    PinholeDistortion,
    PinholeIntrinsics,
    Timestamp,
)
from py123d.datatypes.modalities.base_modality import BaseModality
from py123d.geometry import BoundingBoxSE3, Polyline2D, PoseSE3, Quaternion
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
from py123d.parser.roadwork4d.roadwork4d_sensor_io import iter_video_jpegs

# Camera axes are right, down, forward. The IMU axes are forward, left, up.
_CAMERA_TO_IMU = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])


def _snippet_city(name: str) -> str:
    # <city>_<video id>_<segment>_<offset>_snippet; city may contain underscores.
    return name.rsplit("_", 4)[0].replace("_", " ").title()


def _ecef_to_enu_rotation(lat: float, lon: float) -> npt.NDArray[np.float64]:
    lat_rad, lon_rad = np.radians([lat, lon])
    slat, slon = np.sin([lat_rad, lon_rad])
    clat, clon = np.cos([lat_rad, lon_rad])
    return np.array([[-slon, clon, 0], [-slat * clon, -slat * slon, clat], [clat * clon, clat * slon, slat]])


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
            filename = f"{filter_name}.yaml"
            path = filters / filename
            if not path.is_file():
                packaged = Path(__file__).with_name("splits") / filename
                if packaged.is_file():
                    path = packaged
            with path.open() as f:
                return set(yaml.safe_load(f)["scenario_tokens"])

        e2e = {p.parent.name for p in core.glob("*_snippet/manifest.json")}
        if (filters / "roadwork4d_all.yaml").is_file():
            e2e.intersection_update(tokens("roadwork4d_all"))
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
        names.intersection_update(e2e)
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
                    root,
                    name,
                    split,
                    include_camera,
                    include_depth,
                    include_map and (core / name / "lanes.json").is_file(),
                    start_time_s,
                    end_time_s,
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
            location=_snippet_city(self.name),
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
        return LogMetadata("roadwork4d", self.split, self.name, _snippet_city(self.name), map_metadata)

    def iter_modalities_sync(self) -> Iterator[ModalitiesSync]:
        core = self.root / "core" / self.name
        with (core / "manifest.json").open() as f:
            manifest = json.load(f)
        with (core / "frames.json").open() as f:
            frames = json.load(f)["frames"]
        with (core / "tracks.json").open() as f:
            instances = json.load(f)["instances"]
        ego = manifest["ego_vehicle"]
        # The release vehicle pose is centred at the camera mount, with ISO axes.
        ego_metadata = EgoStateSE3Metadata(
            vehicle_name="Honda Civic",
            width=ego["width_m"],
            length=ego["length_m"],
            height=ego["height_m"],
            wheel_base=ego["wheelbase_m"],
            center_to_imu_se3=PoseSE3(
                ego["front_bumper_offset_m"] - ego["length_m"] / 2,
                0,
                ego["height_m"] / 2 - ego["camera_height_m"],
                1,
                0,
                0,
                0,
            ),
            rear_axle_to_imu_se3=PoseSE3(-ego["wheelbase_m"] / 2, 0, -ego["camera_height_m"], 1, 0, 0, 0),
        )
        box_metadata = BoxDetectionsSE3Metadata(ROADWork4DBoxDetectionLabel)
        labels = {cat["name"]: ROADWork4DBoxDetectionLabel(cat["id"]) for cat in manifest["categories"]}
        origin = manifest["projection_origin"]
        ecef_to_enu = _ecef_to_enu_rotation(origin["lat"], origin["lon"])
        width, height = manifest["image"]["width"], manifest["image"]["height"]
        intrinsics = PinholeIntrinsics(**manifest["cameras"]["pinhole"]["intrinsics"])
        camera_metadata = PinholeCameraMetadata(
            camera_name="dashcam",
            camera_id=CameraID.PCAM_F0,
            width=width,
            height=height,
            intrinsics=intrinsics,
            distortion=PinholeDistortion(manifest["cameras"]["simple_radial"]["intrinsics"]["k1"], 0, 0, 0, 0),
            is_undistorted=False,
            camera_to_imu_se3=PoseSE3.from_R_t(_CAMERA_TO_IMU, np.zeros(3)),
        )
        # A point cloud computed from the depth maps of the camera, not measured by a lidar.
        lidar_metadata = LidarMetadata(
            "depth_pseudo_lidar",
            LidarID.LIDAR_FRONT,
            lidar_model=LidarModel("pseudo lidar from camera depth", LidarScanPattern.UNKNOWN),
        )
        normalized_k = [intrinsics.fx / width, intrinsics.fy / height, intrinsics.cx / width, intrinsics.cy / height]
        depth_path = Path("depth") / self.name / "depth.h5"
        if self.include_depth and not (self.root / depth_path).is_file():
            raise FileNotFoundError(f"Missing {self.root / depth_path}. Disable include_depth for core-only data.")

        # The release's ENU z is signed distance to a fitted road plane. Applying
        # that independently to each object distorts camera-to-box distances.
        # Anchor the first pose at its released XYZ and transform every ECEF offset rigidly.
        first = frames[0]
        anchor_ecef = np.array(first["pose_ecef"]["translation"])
        if first.get("pose_enu_vehicle") is not None:
            anchor_enu = np.array(first["pose_enu_vehicle"]["translation"])
        else:
            to_ecef = Transformer.from_crs("EPSG:4979", "EPSG:4978", always_xy=True)
            origin_ecef = to_ecef.transform(origin["lon"], origin["lat"], 0.0)
            anchor_enu = ecef_to_enu @ (anchor_ecef - origin_ecef)
            plane = manifest["ground_plane_ecef"]
            anchor_enu[2] = np.dot(plane[:3], anchor_ecef) + plane[3]

        def local_position(ecef: list[float]) -> npt.NDArray[np.float64]:
            return anchor_enu + ecef_to_enu @ (ecef - anchor_ecef)

        rollout = [
            frame
            for frame in frames
            if frame["timestamp_s"] >= self.start_time_s
            and (self.end_time_s is None or frame["timestamp_s"] < self.end_time_s)
        ]
        if not rollout:
            raise ValueError(f"{self.name}: no frames in the requested rollout window")
        image_dir = Path("images") / self.name
        with ExitStack() as stack:
            video_jpegs = None
            if self.include_camera and not all((self.root / image_dir / f["image_name"]).is_file() for f in rollout):
                video_path = self.root / "video" / f"{self.name}.mp4"
                frame_ids = [f["frame_id"] for f in rollout]
                video_jpegs = stack.enter_context(
                    closing(iter_video_jpegs(video_path, manifest["source_fps"], frame_ids))
                )
            for frame in rollout:
                timestamp = Timestamp.from_us(round(frame["timestamp_s"] * 1e6))
                camera_pose = frame["pose_ecef"]
                pose = PoseSE3.from_R_t(
                    ecef_to_enu @ Quaternion(*camera_pose["rotation_wxyz"]).rotation_matrix @ _CAMERA_TO_IMU.T,
                    local_position(camera_pose["translation"]),
                )
                boxes = []
                for box in frame["annotations"]:
                    instance_id = box["instance_id"]
                    instance = instances.get(str(instance_id))
                    if instance is None:
                        continue
                    rotation = ecef_to_enu @ Quaternion(*box["rotation_wxyz"]).rotation_matrix
                    center = PoseSE3.from_R_t(rotation, local_position(box["translation_ecef"]))
                    boxes.append(
                        BoxDetectionSE3(
                            BoxDetectionAttributes(labels[instance["category"]], f"{self.name}/{instance_id}"),
                            BoundingBoxSE3(center, *box["size_lwh"]),
                        )
                    )
                modalities: list[BaseModality] = [
                    EgoStateSE3.from_imu(pose, ego_metadata, timestamp),
                    BoxDetectionsSE3(boxes, timestamp, box_metadata),
                ]
                if self.include_camera:
                    if video_jpegs is None:
                        camera = ParsedCamera(
                            camera_metadata, timestamp, None, self.root, image_dir / frame["image_name"]
                        )
                    else:
                        camera = ParsedCamera(camera_metadata, timestamp, None, byte_string=next(video_jpegs))
                    modalities.append(camera)
                if self.include_depth:
                    modalities.append(
                        ParsedLidar(
                            lidar_metadata,
                            timestamp,
                            timestamp,
                            self.root,
                            depth_path,
                            load_kwargs={"frame_id": frame["frame_id"], "normalized_intrinsics": normalized_k},
                        )
                    )
                yield ModalitiesSync(timestamp, modalities)
