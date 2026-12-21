"""Static constants and metadata builders for the Griffin parser.

Griffin [1]_ is an aerial-ground cooperative perception dataset collected in
CARLA. This parser converts the **vehicle-side** (ground agent): four cardinal
108.8 deg-FoV RGB cameras (1920x1080) and a single 80-beam top LiDAR at 10 Hz,
together with ego poses and 3D box annotations.

Subsets and splits
------------------
Griffin ships four altitude-stratified subsets. Each subset has its own
official ``train`` / ``val`` partition (there is no ``test`` split); the
partition is defined by scene name in ``split_datas/{subset}.json`` and embedded
in this package under :mod:`py123d.parser.griffin.splits`.

References
----------
.. [1] Wang et al., "Griffin: Aerial-Ground Cooperative Detection and Tracking
   Dataset and Benchmark", arXiv preprint 2503.06983 (2025).
.. [2] Official toolkit: https://github.com/wang-jh18-SVM/Griffin
"""

from __future__ import annotations

from typing import Any, Dict, List

from py123d.datatypes.detections.box_detections_metadata import BoxDetectionsSE3Metadata
from py123d.datatypes.sensors.base_camera import CameraID
from py123d.datatypes.sensors.lidar import LidarModel, LidarScanPattern
from py123d.geometry import PoseSE3
from py123d.parser.registry import GriffinBoxDetectionLabel

# ----------------------------------------------------------------------------------------------------------------------
# Subsets and splits
# ----------------------------------------------------------------------------------------------------------------------

# The four released subsets. Each maps to one ``split_datas/{subset}.json`` file.
GRIFFIN_SUBSETS: List[str] = [
    "griffin_50scenes_25m",
    "griffin_50scenes_40m",
    "griffin_50scenes_55m",
    "griffin_100scenes_random",
]

# Griffin only provides train/val partitions (no held-out test split).
GRIFFIN_SPLIT_KINDS: List[str] = ["train", "val"]

# Public split identifiers, e.g. ``griffin_50scenes_25m_train``. The subset
# prefix selects which ``griffin-release`` tree (and embedded split file) to use.
GRIFFIN_SPLITS: List[str] = [f"{subset}_{kind}" for subset in GRIFFIN_SUBSETS for kind in GRIFFIN_SPLIT_KINDS]


def split_to_subset_and_kind(split: str) -> tuple[str, str]:
    """Decompose a Griffin split identifier into ``(subset, kind)``.

    :param split: A split id such as ``"griffin_50scenes_25m_train"``.
    :return: Tuple of ``(subset, kind)``, e.g. ``("griffin_50scenes_25m", "train")``.
    :raises ValueError: If ``split`` is not a recognized Griffin split.
    """
    for subset in GRIFFIN_SUBSETS:
        for kind in GRIFFIN_SPLIT_KINDS:
            if split == f"{subset}_{kind}":
                return subset, kind
    raise ValueError(f"Unrecognized Griffin split '{split}'. Available: {GRIFFIN_SPLITS}")


# ----------------------------------------------------------------------------------------------------------------------
# Sensors
# ----------------------------------------------------------------------------------------------------------------------

# Vehicle-side cameras: four wide-FoV cameras in cardinal directions, mapped onto
# the canonical front/back/left/right pinhole ids. The dict keys are the on-disk
# directory and calibration names.
GRIFFIN_VEHICLE_CAMERA_MAPPING: Dict[str, CameraID] = {
    "front": CameraID.PCAM_F0,
    "back": CameraID.PCAM_B0,
    "left": CameraID.PCAM_L0,
    "right": CameraID.PCAM_R0,
}

GRIFFIN_CAMERA_WIDTH: int = 1920
GRIFFIN_CAMERA_HEIGHT: int = 1080

# Griffin LiDAR points are stored in the frame of the lidar (the loader moves them to the ego frame); we model
# them as a single merged top LiDAR. The on-disk calibration/sensor name is ``lidar_top``.
GRIFFIN_LIDAR_SENSOR_NAME: str = "lidar_top"

# LiDAR sweep period: 80-beam sensor at 10 Hz. Griffin frame ids are 6-digit,
# zero-padded indices spaced 0.1 s apart, so frame ``N`` occurs at
# ``N * GRIFFIN_LIDAR_PERIOD_US`` microseconds (see official converter's
# ``_frame_number_to_nuscenes_timestamp``).
GRIFFIN_LIDAR_PERIOD_US: int = 100_000

# The lidar is a simulated spinning lidar of CARLA with 80 beams [1]_. The files give no ring and no beam elevations.
GRIFFIN_LIDAR_MODEL: LidarModel = LidarModel(
    "CARLA ray-cast lidar (80 beams)", LidarScanPattern.SPINNING, num_lasers=80
)

# ----------------------------------------------------------------------------------------------------------------------
# Detections
# ----------------------------------------------------------------------------------------------------------------------

# Raw Griffin label type (case-insensitive) -> native Griffin box-detection label.
# Mirrors ``obj_type_mapping`` in the official converter but preserves native
# granularity (truck/bus/motorcycle) instead of collapsing into the 3 benchmark
# classes; the collapse to a unified taxonomy happens in ``to_default``.
# Non-traffic CARLA props (e.g. "Soldier", "Military") are intentionally absent
# and are skipped by the parser rather than mislabeled.
GRIFFIN_BOX_DETECTION_FROM_STR: Dict[str, GriffinBoxDetectionLabel] = {
    "pedestrian": GriffinBoxDetectionLabel.PEDESTRIAN,
    "car": GriffinBoxDetectionLabel.CAR,
    "truck": GriffinBoxDetectionLabel.TRUCK,
    "bus": GriffinBoxDetectionLabel.BUS,
    "motorcycle": GriffinBoxDetectionLabel.MOTORCYCLE,
    "bicycle": GriffinBoxDetectionLabel.BICYCLE,
}

GRIFFIN_BOX_DETECTIONS_SE3_METADATA = BoxDetectionsSE3Metadata(box_detection_label_class=GriffinBoxDetectionLabel)

# ----------------------------------------------------------------------------------------------------------------------
# Ego vehicle
# ----------------------------------------------------------------------------------------------------------------------

# Griffin's ground agent is a standard CARLA passenger vehicle (Lincoln MKZ
# 2017, CARLA's default ego). The ego frame coincides with the IMU frame, hence
# the identity ``center_to_imu`` / ``rear_axle_to_imu``. Built lazily to keep
# ``EgoStateSE3Metadata`` out of module import time.
_GRIFFIN_EGO_STATE_SE3_METADATA = None


def build_griffin_ego_metadata():
    """Build the (cached) Griffin ego metadata.

    :return: The :class:`~py123d.datatypes.vehicle_state.ego_state_metadata.EgoStateSE3Metadata`
        describing the Griffin ground vehicle.
    """
    global _GRIFFIN_EGO_STATE_SE3_METADATA  # noqa: PLW0603
    if _GRIFFIN_EGO_STATE_SE3_METADATA is None:
        from py123d.datatypes.vehicle_state.ego_state_metadata import EgoStateSE3Metadata

        _GRIFFIN_EGO_STATE_SE3_METADATA = EgoStateSE3Metadata(
            vehicle_name="griffin_carla_vehicle",
            width=1.85,
            length=4.79,
            height=1.49,
            wheel_base=2.86,
            center_to_imu_se3=PoseSE3.identity(),
            rear_axle_to_imu_se3=PoseSE3.identity(),
        )
    return _GRIFFIN_EGO_STATE_SE3_METADATA


# ----------------------------------------------------------------------------------------------------------------------
# Drone (UAV) side
# ----------------------------------------------------------------------------------------------------------------------

# Drone-side cameras: the four cardinal cameras plus a downward-looking (nadir)
# ``bottom`` camera, mapped onto pinhole ids. The dict keys are the on-disk
# directory and calibration names. Unlike the vehicle, the drone has no LiDAR.
GRIFFIN_DRONE_CAMERA_MAPPING: Dict[str, CameraID] = {
    "front": CameraID.PCAM_F0,
    "back": CameraID.PCAM_B0,
    "left": CameraID.PCAM_L0,
    "right": CameraID.PCAM_R0,
    "bottom": CameraID.PCAM_D0,  # nadir / downward-looking
}

# Frame period for the drone side. Griffin renders all agents synchronously at
# 10 Hz; the drone has no LiDAR to anchor timing, so frame ``N`` is placed on the
# same 0.1 s grid as the vehicle side (mirrors ``GRIFFIN_LIDAR_PERIOD_US``).
GRIFFIN_CAMERA_PERIOD_US: int = 100_000

# Custom-modality id carrying aerial-specific state for the UAV ego.
GRIFFIN_DRONE_AERIAL_MODALITY_ID: str = "aerial"

# Static, log-scoped facts about the aerial agent. Per Griffin's design the UAV
# carries 5 RGB cameras (4 cardinal + 1 nadir) and no LiDAR; each camera's
# gimbal / mount orientation is encoded in its sensor-to-ego extrinsic, so it is
# referenced here rather than duplicated as a separate field.
GRIFFIN_DRONE_AERIAL_STATIC_METADATA: Dict[str, Any] = {
    "platform": "uav_drone",
    "agent_type": "uav",
    "has_lidar": False,
    "num_cameras": len(GRIFFIN_DRONE_CAMERA_MAPPING),
    "nadir_camera": "bottom",
    "gimbal_note": "per-camera gimbal/mount is encoded in each camera's sensor-to-ego extrinsic",
}

# Griffin's aerial agent is a simulated UAV. We model it as a single-agent ego
# (Path 1): it reuses ``EgoStateSE3`` with representative sub-metre dimensions and
# a meaningless ``wheel_base`` of 0. The ego frame coincides with the IMU frame
# (identity extrinsics), matching the vehicle-side convention. Built lazily to
# keep ``EgoStateSE3Metadata`` out of module import time.
_GRIFFIN_DRONE_EGO_STATE_SE3_METADATA = None


def build_griffin_drone_ego_metadata():
    """Build the (cached) Griffin UAV ego metadata.

    :return: The :class:`~py123d.datatypes.vehicle_state.ego_state_metadata.EgoStateSE3Metadata`
        describing the Griffin aerial agent.
    """
    global _GRIFFIN_DRONE_EGO_STATE_SE3_METADATA  # noqa: PLW0603
    if _GRIFFIN_DRONE_EGO_STATE_SE3_METADATA is None:
        from py123d.datatypes.vehicle_state.ego_state_metadata import EgoStateSE3Metadata

        _GRIFFIN_DRONE_EGO_STATE_SE3_METADATA = EgoStateSE3Metadata(
            vehicle_name="griffin_carla_uav",
            width=0.45,
            length=0.45,
            height=0.25,
            wheel_base=0.0,
            center_to_imu_se3=PoseSE3.identity(),
            rear_axle_to_imu_se3=PoseSE3.identity(),
        )
    return _GRIFFIN_DRONE_EGO_STATE_SE3_METADATA
