"""A synthetic 123D log exported to NCore and read back with NCore's own readers: the rays of every lidar have to land
on the static points they measured, whatever the lidar storage (merged or per sensor, as measured or compensated)."""

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pyarrow as pa
import pytest

pytest.importorskip("ncore", reason="the NCore exporter needs the 'ncore' extra")

from ncore.data.v4 import (  # noqa: E402
    CuboidsComponent,
    LidarSensorComponent,
    PosesComponent,
    SequenceComponentGroupsReader,
)
from scipy.spatial.transform import Rotation  # noqa: E402

from py123d.api.scene.arrow.arrow_scene_api import ArrowSceneAPI  # noqa: E402
from py123d.api.scene.arrow.modalities.arrow_box_detections_se3 import ArrowBoxDetectionsSE3Writer  # noqa: E402
from py123d.api.scene.arrow.modalities.arrow_lidar import ArrowLidarWriter  # noqa: E402
from py123d.api.utils.arrow_metadata_utils import add_metadata_to_arrow_schema  # noqa: E402
from py123d.datatypes import Timestamp  # noqa: E402
from py123d.datatypes.detections.box_detections import (  # noqa: E402
    BoxDetectionAttributes,
    BoxDetectionSE3,
    BoxDetectionsSE3,
)
from py123d.datatypes.detections.box_detections_metadata import BoxDetectionsSE3Metadata  # noqa: E402
from py123d.datatypes.sensors.lidar import (  # noqa: E402
    Lidar,
    LidarFeature,
    LidarID,
    LidarMergedMetadata,
    LidarMetadata,
)
from py123d.datatypes.vehicle_state.dynamic_state import DynamicStateSE3Index  # noqa: E402
from py123d.datatypes.vehicle_state.ego_state_metadata import EgoStateSE3Metadata  # noqa: E402
from py123d.exporter.ncore.ncore_exporter import NCoreExportConfig, PoseInterpolator, export_log_to_ncore  # noqa: E402
from py123d.geometry.bounding_box import BoundingBoxSE3  # noqa: E402
from py123d.geometry.geometry_index import PoseSE3Index  # noqa: E402
from py123d.geometry.pose import PoseSE3  # noqa: E402
from py123d.parser.registry import NuScenesBoxDetectionLabel  # noqa: E402

from ...api.scene.conftest import make_log_metadata, write_sync_arrow  # noqa: E402

EGO_STEP_US, NUM_EGO = 100_000, 11  # 10 Hz for 1 s
SWEEP_US, POINTS_PER_SWEEP = 90_000, 400
#: a rear axle 1.3 m behind and 0.3 m below the IMU; the box centre 0.8 m (half the height) above the rear axle
EGO_METADATA = EgoStateSE3Metadata(
    vehicle_name="test_vehicle",
    width=2.0,
    length=4.5,
    height=1.6,
    wheel_base=2.8,
    center_to_imu_se3=PoseSE3(0.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0),
    rear_axle_to_imu_se3=PoseSE3(-1.3, 0.0, -0.3, 1.0, 0.0, 0.0, 0.0),
)
LIDARS = {
    LidarID.LIDAR_TOP: LidarMetadata("top", LidarID.LIDAR_TOP, PoseSE3(0.2, 0.0, 1.5, 1.0, 0.0, 0.0, 0.0)),
    LidarID.LIDAR_FRONT: LidarMetadata("front", LidarID.LIDAR_FRONT, PoseSE3(2.5, 0.0, 0.3, 1.0, 0.0, 0.0, 0.0)),
}


def _imu_to_global(timestamps_us: np.ndarray) -> np.ndarray:
    """A car at 12 m/s turning at 0.3 rad/s, sampled at the ego states."""
    poses = np.tile(np.eye(4), (len(timestamps_us), 1, 1))
    t = timestamps_us / 1e6
    poses[:, :3, :3] = Rotation.from_euler("Z", (0.5 + 0.3 * t)[:, None]).as_matrix()
    poses[:, :3, 3] = np.stack([100.0 + 12.0 * t, 50.0 + 2.0 * t, 3.0 + 0.1 * t], axis=1)
    return poses


EGO_TS = np.arange(NUM_EGO, dtype=np.int64) * EGO_STEP_US
TRAJECTORY = PoseInterpolator(EGO_TS, _imu_to_global(EGO_TS))  # the exporter interpolates between ego states, too
STATIC_POINTS = np.random.default_rng(7).uniform([-30.0, -30.0, -2.0], [30.0, 30.0, 4.0], (POINTS_PER_SWEEP, 3))
STATIC_POINTS = STATIC_POINTS[np.linalg.norm(STATIC_POINTS[:, :2], axis=1) > 8.0] + [100.0, 50.0, 3.0]


def _write_ego(log_dir: Path) -> None:
    key = EGO_METADATA.modality_key
    poses = [PoseSE3.from_transformation_matrix(pose).tolist() for pose in _imu_to_global(EGO_TS)]
    schema = pa.schema(
        [
            (f"{key}.timestamp_us", pa.int64()),
            (f"{key}.imu_se3", pa.list_(pa.float64(), len(PoseSE3Index))),
            (f"{key}.dynamic_state_se3", pa.list_(pa.float64(), len(DynamicStateSE3Index))),
        ]
    )
    table = pa.table(
        {
            f"{key}.timestamp_us": EGO_TS.tolist(),
            f"{key}.imu_se3": poses,
            f"{key}.dynamic_state_se3": [[0.0] * len(DynamicStateSE3Index)] * NUM_EGO,
        },
        schema=add_metadata_to_arrow_schema(schema, EGO_METADATA),
    )
    with pa.OSFile(str(log_dir / f"{key}.arrow"), "wb") as sink, pa.ipc.new_file(sink, table.schema) as writer:
        writer.write_table(table)


def _sweep(start_us: int, lidar_id: LidarID, compensated_to: Optional[int], with_times: bool) -> Lidar:
    """The static points as one lidar measures them during ``[start, start + SWEEP_US]``, in the IMU frame: each at
    its own time, or all compensated into the frame at ``compensated_to``."""
    point_ts = np.linspace(start_us, start_us + SWEEP_US, len(STATIC_POINTS)).astype(np.int64)
    poses = TRAJECTORY(point_ts if compensated_to is None else np.full(len(point_ts), compensated_to))
    xyz = np.einsum("nji,nj->ni", poses[:, :3, :3], STATIC_POINTS - poses[:, :3, 3])
    features = {
        LidarFeature.IDS.serialize(): np.full(len(xyz), lidar_id.value, dtype=np.uint8),
        LidarFeature.INTENSITY.serialize(): np.full(len(xyz), 51, dtype=np.uint8),
    }
    if with_times:
        features[LidarFeature.TIMESTAMPS.serialize()] = point_ts
    return Lidar(
        timestamp=Timestamp.from_us(start_us),
        timestamp_end=Timestamp.from_us(start_us + SWEEP_US),
        metadata=LIDARS[lidar_id],
        point_cloud_3d=xyz.astype(np.float32),
        point_cloud_features=features,
    )


def _write_lidars(log_dir: Path, merged: bool, compensated: Optional[str], with_times: bool) -> None:
    starts = range(0, (NUM_EGO - 1) * EGO_STEP_US, EGO_STEP_US)
    tables = {LidarID.LIDAR_MERGED: list(LIDARS)} if merged else {lidar_id: [lidar_id] for lidar_id in LIDARS}
    for table_id, lidar_ids in tables.items():
        metadata = LidarMergedMetadata(dict(LIDARS)) if merged else LIDARS[table_id]
        writer = ArrowLidarWriter(
            log_dir=log_dir,
            metadata=metadata,
            log_metadata=make_log_metadata(),
            lidar_store_option="binary",
            lidar_codec="ipc",
        )
        for start in starts:
            reference = {None: None, "start": start, "end": start + SWEEP_US}[compensated]
            parts = [_sweep(start, lidar_id, reference, with_times) for lidar_id in lidar_ids]
            features = {
                name: np.concatenate([p.point_cloud_features[name] for p in parts])
                for name in parts[0].point_cloud_features
            }
            writer.write_modality(
                Lidar(
                    timestamp=parts[0].timestamp,
                    timestamp_end=parts[0].timestamp_end,
                    metadata=metadata,
                    point_cloud_3d=np.concatenate([p.point_cloud_3d for p in parts]),
                    point_cloud_features=features,
                )
            )
        writer.close()


def _write_boxes(log_dir: Path) -> None:
    metadata = BoxDetectionsSE3Metadata(box_detection_label_class=NuScenesBoxDetectionLabel)
    writer = ArrowBoxDetectionsSE3Writer(log_dir=log_dir, metadata=metadata)
    for row in range(NUM_EGO):
        box = BoundingBoxSE3(PoseSE3(110.0 + row, 52.0, 3.5, 1.0, 0.0, 0.0, 0.0), 4.5, 1.9, 1.6)
        car = BoxDetectionSE3(BoxDetectionAttributes(NuScenesBoxDetectionLabel.VEHICLE_CAR, "car_1"), box)
        writer.write_modality(BoxDetectionsSE3([car], Timestamp.from_us(row * EGO_STEP_US), metadata))
    writer.close()


def _make_log(tmp_path: Path, merged: bool = True, compensated: Optional[str] = None, with_times: bool = True) -> Path:
    log_dir = tmp_path / "logs" / "test-dataset_train" / "log_001"
    log_dir.mkdir(parents=True)
    _write_ego(log_dir)
    write_sync_arrow(
        log_dir, NUM_EGO, EGO_STEP_US, make_log_metadata(), {EGO_METADATA.modality_key: list(range(NUM_EGO))}
    )
    _write_lidars(log_dir, merged, compensated, with_times)
    _write_boxes(log_dir)
    return log_dir


def _read(sequence_json: Path) -> SequenceComponentGroupsReader:
    return SequenceComponentGroupsReader([sequence_json])


def _rays_in_world(reader: SequenceComponentGroupsReader) -> Dict[str, List[np.ndarray]]:
    """Every exported return in the NCore world frame, placed with the rig pose at its own time stamp."""
    poses = next(iter(reader.open_component_readers(PosesComponent.Reader).values()))
    rig_poses, rig_ts = poses.get_dynamic_pose("rig", "world")
    rig_to_world = PoseInterpolator(np.asarray(rig_ts, np.int64), np.asarray(rig_poses, np.float64))
    world = {}
    for name, lidar in reader.open_component_readers(LidarSensorComponent.Reader).items():
        sensor_to_rig = np.asarray(poses.get_static_pose(name, "rig"), np.float64)
        world[name] = []
        for frame_end in lidar.frames_timestamps_us[:, 1]:
            direction = lidar.get_frame_ray_bundle_data(int(frame_end), "direction").astype(np.float64)
            point_ts = lidar.get_frame_ray_bundle_data(int(frame_end), "timestamp_us").astype(np.int64)
            distance = lidar.get_frame_ray_bundle_return_data(int(frame_end), "distance_m", return_index=0)
            in_sensor = direction * distance.astype(np.float64)[:, None]
            in_rig = in_sensor @ sensor_to_rig[:3, :3].T + sensor_to_rig[:3, 3]
            pose = rig_to_world(point_ts)
            world[name].append(np.einsum("nij,nj->ni", pose[:, :3, :3], in_rig) + pose[:, :3, 3])
    return world


def _static_points_in_world(reader: SequenceComponentGroupsReader) -> np.ndarray:
    poses = next(iter(reader.open_component_readers(PosesComponent.Reader).values()))
    global_to_world = np.linalg.inv(np.asarray(poses.get_static_pose("world", "world_global"), np.float64))
    return STATIC_POINTS @ global_to_world[:3, :3].T + global_to_world[:3, 3]


def _assert_rays_hit_the_static_points(sequence_json: Path, lidars: set) -> None:
    reader = _read(sequence_json)
    world = _rays_in_world(reader)
    assert set(world) == lidars
    expected = _static_points_in_world(reader)
    for name, sweeps in world.items():
        assert len(sweeps) == NUM_EGO - 1, name
        for points in sweeps:
            nearest = np.min(np.linalg.norm(points[:, None] - expected[None], axis=2), axis=1)
            assert nearest.max() < 2e-3, name  # float32 storage


@pytest.mark.parametrize("merged", [True, False])
def test_measured_points_land_on_the_static_world(tmp_path: Path, merged: bool):
    log_dir = _make_log(tmp_path, merged=merged)
    sequence_json = export_log_to_ncore(log_dir, tmp_path / "out", NCoreExportConfig(cameras=[]))
    _assert_rays_hit_the_static_points(sequence_json, {"lidar_top", "lidar_front"})


@pytest.mark.parametrize("compensated", ["start", "end"])
def test_compensated_points_are_moved_back_to_where_they_were_measured(tmp_path: Path, compensated: str):
    log_dir = _make_log(tmp_path, compensated=compensated)
    config = NCoreExportConfig(cameras=[], lidar_compensated_to=compensated)
    _assert_rays_hit_the_static_points(
        export_log_to_ncore(log_dir, tmp_path / "out", config), {"lidar_top", "lidar_front"}
    )


def test_compensated_points_taken_as_measured_miss_the_static_world(tmp_path: Path):
    """The check above can fail: a compensated log exported as measured lands off the static points."""
    log_dir = _make_log(tmp_path, compensated="start")
    with pytest.raises(AssertionError):
        _assert_rays_hit_the_static_points(
            export_log_to_ncore(log_dir, tmp_path / "out", NCoreExportConfig(cameras=[])), {"lidar_top", "lidar_front"}
        )


def test_a_log_without_point_time_stamps_needs_the_compensation_time(tmp_path: Path):
    log_dir = _make_log(tmp_path, compensated="end", with_times=False)
    with pytest.raises(ValueError, match="lidar_compensated_to"):
        export_log_to_ncore(log_dir, tmp_path / "out", NCoreExportConfig(cameras=[]))
    assert not (tmp_path / "out").exists()  # nothing written
    config = NCoreExportConfig(cameras=[], lidar_compensated_to="end")
    sequence_json = export_log_to_ncore(log_dir, tmp_path / "out", config)
    reader = _read(sequence_json)
    for lidar in reader.open_component_readers(LidarSensorComponent.Reader).values():
        for start, end in lidar.frames_timestamps_us:
            assert set(lidar.get_frame_ray_bundle_data(int(end), "timestamp_us").tolist()) == {int(start) + SWEEP_US}
    _assert_rays_hit_the_static_points(sequence_json, {"lidar_top", "lidar_front"})


def test_the_rig_is_the_rear_axle_on_the_ground(tmp_path: Path):
    log_dir = _make_log(tmp_path)
    reader = _read(export_log_to_ncore(log_dir, tmp_path / "out", NCoreExportConfig(cameras=[])))
    bbox = reader.get_sequence_meta().generic_meta_data["vehicle-bbox"]
    assert bbox["centroid"] == pytest.approx([1.3, 0.0, 0.8])  # half the height above the ground
    poses = next(iter(reader.open_component_readers(PosesComponent.Reader).values()))
    assert np.asarray(poses.get_static_pose("lidar_top", "rig"))[:3, 3] == pytest.approx([1.5, 0.0, 1.8])


def test_an_empty_list_exports_no_lidar_and_an_unknown_id_is_an_error(tmp_path: Path):
    log_dir = _make_log(tmp_path)
    reader = _read(export_log_to_ncore(log_dir, tmp_path / "out", NCoreExportConfig(cameras=[], lidars=[])))
    assert reader.open_component_readers(LidarSensorComponent.Reader) == {}
    with pytest.raises(ValueError, match="no lidar"):
        export_log_to_ncore(log_dir, tmp_path / "out2", NCoreExportConfig(cameras=[], lidars=["lidar_back"]))
    assert not (tmp_path / "out2").exists()


def test_one_lidar_of_a_merged_table(tmp_path: Path):
    log_dir = _make_log(tmp_path)
    config = NCoreExportConfig(cameras=[], lidars=["lidar_front"])
    _assert_rays_hit_the_static_points(export_log_to_ncore(log_dir, tmp_path / "out", config), {"lidar_front"})


def test_unreadable_sweeps_are_left_out(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    log_dir = _make_log(tmp_path)
    read = ArrowSceneAPI.get_lidar_at_timestamp

    def without_the_third_sweep(self, timestamp, lidar_id, criteria="exact"):
        return None if int(timestamp) == 2 * EGO_STEP_US else read(self, timestamp, lidar_id, criteria)

    monkeypatch.setattr(ArrowSceneAPI, "get_lidar_at_timestamp", without_the_third_sweep)
    reader = _read(export_log_to_ncore(log_dir, tmp_path / "out", NCoreExportConfig(cameras=[])))
    for lidar in reader.open_component_readers(LidarSensorComponent.Reader).values():
        assert len(lidar.frames_timestamps_us) == NUM_EGO - 2
        assert 2 * EGO_STEP_US not in lidar.frames_timestamps_us[:, 0].tolist()


def test_the_boxes_get_nurec_class_names(tmp_path: Path):
    log_dir = _make_log(tmp_path)
    reader = _read(export_log_to_ncore(log_dir, tmp_path / "out", NCoreExportConfig(cameras=[], lidars=[])))
    observations = list(reader.open_component_readers(CuboidsComponent.Reader)["autolabel"].get_observations())
    assert {o.class_id for o in observations} == {"automobile"}
    assert len(observations) == NUM_EGO - 1  # the window is half open at its end


def test_boxes_the_scene_cannot_read_are_an_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    log_dir = _make_log(tmp_path)
    monkeypatch.setattr(ArrowSceneAPI, "get_box_detections_se3_metadata", lambda self: None)  # an unknown label class
    with pytest.raises(ValueError, match="box_detections_se3.arrow cannot be read"):
        export_log_to_ncore(log_dir, tmp_path / "out", NCoreExportConfig(cameras=[]))
    assert not (tmp_path / "out").exists()
