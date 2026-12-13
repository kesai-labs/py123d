"""Constants of the Zenseact Open Dataset (ZOD): Frames, Sequences and Drives.

Conventions (ZOD devkit ``zod`` 0.8.0, paper arXiv:2305.02008):

- Reference ("ego") frame: ISO 8855 (x forward, y left, z up) with the origin at the center of the rear axle
  (paper, Sec. 3.2). This is the 123D IMU frame of ZOD logs.
- LiDAR: one ``.npy`` file per scan holds the points of all three Velodynes (one VLS-128, two VLP-16) in the frame of
  the VLS-128 (``Lidar.VELODYNE``). The scans of Sequences and Drives are motion compensated to the scan time in the
  file name (``is_compensated`` true in the info), those of Frames are not: each point is in the lidar frame at its
  own time (false). ``calibration.json`` ``FC.lidar_extrinsics`` is the pose of that frame in the reference frame
  (``zod/data_classes/calibration.py``). The per-point ``timestamp`` is in microseconds relative to the scan time in
  the file name (``zod/data_classes/sensor.py``, ``LidarData.from_npy``).
- Ego motion: ``ego_motion.json`` holds 4x4 poses of the reference frame in a local frame, at UTC epoch timestamps in
  seconds (``zod/data_classes/ego_motion.py``).
- 3D boxes: ``object_detection.json`` gives center, size (length, width, height) and orientation quaternion in the
  ``Lidar.VELODYNE`` frame (``zod/anno/object.py``), for the keyframe.
"""

from typing import Dict, List, Tuple

import numpy as np

from py123d.datatypes.detections.box_detections_metadata import BoxDetectionsSE3Metadata
from py123d.datatypes.sensors.base_camera import CameraID
from py123d.datatypes.sensors.lidar import LidarID, LidarModel, LidarScanPattern
from py123d.datatypes.sensors.radar import RadarID
from py123d.datatypes.vehicle_state.ego_state_metadata import EgoStateSE3Metadata
from py123d.geometry import PoseSE3
from py123d.parser.registry import ZodBoxDetectionLabel

ZOD_DATASET_NAME = "zod"

# 123D split name -> (subset, version, key in ``trainval-<subset>-<version>.json``, zod/constants.py TRAINVAL_FILES).
# Entries listed under "blacklisted" are never converted. The ids of frames, sequences and drives overlap.
ZOD_SPLITS: Dict[str, Tuple[str, str, str]] = {
    f"{prefix}_{key}": (subset, version, key)
    for subset, base in (("frames", "zod"), ("sequences", "zod-sequences"), ("drives", "zod-drives"))
    for version, prefix in (("full", base), ("mini", f"{base}-mini"))
    for key in ("train", "val")
}
ZOD_TRAINVAL_FILE = "trainval-{subset}-{version}.json"

# Front camera: Kannala-Brandt model (calibration "camera_type": "kannala"), the blurred images (the devkit default).
ZOD_CAMERA_ID = CameraID.KBCAM_F0
ZOD_CAMERA_DIR = "camera_front_blur"

# Front radar of the Sequences and Drives (calibration "radar_extrinsics"): one file per entry with all its scans.
ZOD_RADAR_ID = RadarID.RADAR_FRONT
ZOD_RADAR_NAME = "front"
# In sync mode, a row takes of every other stream (camera, OxTS, vehicle data) the sample nearest to it within 50 ms:
# half a camera period (10.1 Hz) and less than half a lidar period (about 9 Hz), so a sample is in at most one row.
ZOD_SYNC_MAX_OFFSET_US = 50_000

# The 2D boxes of the keyframe image come from two annotation projects, their origins.
ZOD_BOX_DETECTIONS_2D_ORIGINS = ("object_detection", "traffic_signs")

# Custom modalities: the scene tags and raw polygons of the keyframe, the vehicle signals (vehicle_data.hdf5 of
# Sequences and Drives).
ZOD_SCENE_MODALITY_ID = "zod_scene"
ZOD_VEHICLE_CONTROLS_MODALITY_ID = "zod_vehicle_controls"
ZOD_VEHICLE_STATE_MODALITY_ID = "zod_vehicle_state"

# The diode index of a point tells which of the three Velodynes measured it. The indices are 1-based: 1-128 the
# VLS-128 on the roof, 129-144 and 145-160 the two VLP-16 (their points lie right and left of the vehicle, so they are
# taken as the right and the left one). (lidar id, lidar name, first diode index, last diode index)
ZOD_LIDAR_DIODE_RANGES: List[Tuple[LidarID, str, int, int]] = [
    (LidarID.LIDAR_TOP, "vls128", 1, 128),
    (LidarID.LIDAR_SIDE_RIGHT, "vlp16_right", 129, 144),
    (LidarID.LIDAR_SIDE_LEFT, "vlp16_left", 145, 160),
]

# The lidar models (ZOD paper, arXiv:2305.02008, Sec. 3.1): a spinning Velodyne VLS-128 on the roof and two spinning
# Velodyne VLP-16. The channel of a point is its diode index within its lidar (0-based). ZOD gives no laser elevations.
ZOD_LIDAR_MODELS: Dict[LidarID, LidarModel] = {
    LidarID.LIDAR_TOP: LidarModel("Velodyne VLS-128", LidarScanPattern.SPINNING, num_lasers=128),
    LidarID.LIDAR_SIDE_RIGHT: LidarModel("Velodyne VLP-16", LidarScanPattern.SPINNING, num_lasers=16),
    LidarID.LIDAR_SIDE_LEFT: LidarModel("Velodyne VLP-16", LidarScanPattern.SPINNING, num_lasers=16),
}

# Points inside this box (in the VLS-128 frame: x right, y forward, z up) are returns from the ego vehicle, removed as
# the devkit does by default (``zod/data_classes/sensor.py``, ``EGO_RETURNS_BOX``).
ZOD_EGO_RETURNS_BOX = np.array([[-1.5, -3.0, -1.5], [1.5, 3.0, 0.5]], dtype=np.float64)

# The ego poses start at the first scan time, while the points of that scan start about 58 ms earlier. Poses are
# extrapolated with the motion of the nearest pose interval for at most this long.
ZOD_MAX_POSE_EXTRAPOLATION_US = 100_000

# Boxes farther than this from the lidar are annotation errors (e.g. one pole at 1.4e16 m among the 4.6M boxes).
ZOD_MAX_BOX_RANGE_M = 500.0

# NOTE: ZOD does not publish the vehicle model or its dimensions. The values are those of a large SUV (Volvo XC90 II:
# length 4.95 m, width 1.92 m without mirrors, height 1.78 m, wheel base 2.98 m, rear overhang about 1.0 m, wheel
# radius about 0.37 m) and are an approximation. The IMU frame is ZOD's reference frame, at the center of the rear axle.
ZOD_EGO_STATE_SE3_METADATA = EgoStateSE3Metadata(
    vehicle_name="zod_vehicle_approximation",
    width=1.92,
    length=4.95,
    height=1.78,
    wheel_base=2.98,
    center_to_imu_se3=PoseSE3(x=1.47, y=0.0, z=0.52, qw=1.0, qx=0.0, qy=0.0, qz=0.0),
    rear_axle_to_imu_se3=PoseSE3.identity(),
)

ZOD_BOX_DETECTIONS_SE3_METADATA = BoxDetectionsSE3Metadata(box_detection_label_class=ZodBoxDetectionLabel)

# (class, type) of the 3D boxes in ``object_detection.json`` (all 100k frames) -> label. A type of None is an object of
# a typed class marked unclear. Other combinations are labeled INCONCLUSIVE.
ZOD_BOX_DETECTION_LABELS: Dict[Tuple[str, object], ZodBoxDetectionLabel] = {
    ("Animal", "Animal"): ZodBoxDetectionLabel.ANIMAL,
    ("DynamicBarrier", None): ZodBoxDetectionLabel.DYNAMIC_BARRIER,
    ("Inconclusive", None): ZodBoxDetectionLabel.INCONCLUSIVE,
    ("Pedestrian", "Pedestrian"): ZodBoxDetectionLabel.PEDESTRIAN,
    ("PoleObject", "Inconclusive"): ZodBoxDetectionLabel.POLE_OBJECT_INCONCLUSIVE,
    ("PoleObject", "LampPole"): ZodBoxDetectionLabel.POLE_OBJECT_LAMP_POLE,
    ("PoleObject", "LandmarkPole"): ZodBoxDetectionLabel.POLE_OBJECT_LANDMARK_POLE,
    ("PoleObject", "LargeLandmarkPole"): ZodBoxDetectionLabel.POLE_OBJECT_LARGE_LANDMARK_POLE,
    ("PoleObject", "Other"): ZodBoxDetectionLabel.POLE_OBJECT_OTHER,
    ("PoleObject", "Pillar"): ZodBoxDetectionLabel.POLE_OBJECT_PILLAR,
    ("PoleObject", None): ZodBoxDetectionLabel.POLE_OBJECT_UNCLEAR,
    ("TrafficBeacon", None): ZodBoxDetectionLabel.TRAFFIC_BEACON,
    ("TrafficGuide", "Attention"): ZodBoxDetectionLabel.TRAFFIC_GUIDE_ATTENTION,
    ("TrafficGuide", "Bollard"): ZodBoxDetectionLabel.TRAFFIC_GUIDE_BOLLARD,
    ("TrafficGuide", "Inconclusive"): ZodBoxDetectionLabel.TRAFFIC_GUIDE_INCONCLUSIVE,
    ("TrafficGuide", "Other"): ZodBoxDetectionLabel.TRAFFIC_GUIDE_OTHER,
    ("TrafficGuide", "Reflector"): ZodBoxDetectionLabel.TRAFFIC_GUIDE_REFLECTOR,
    ("TrafficGuide", "SnowMarker"): ZodBoxDetectionLabel.TRAFFIC_GUIDE_SNOW_MARKER,
    ("TrafficGuide", None): ZodBoxDetectionLabel.TRAFFIC_GUIDE_UNCLEAR,
    ("TrafficSign", None): ZodBoxDetectionLabel.TRAFFIC_SIGN,
    ("TrafficSignal", None): ZodBoxDetectionLabel.TRAFFIC_SIGNAL,
    ("Vehicle", "Bus"): ZodBoxDetectionLabel.VEHICLE_BUS,
    ("Vehicle", "Car"): ZodBoxDetectionLabel.VEHICLE_CAR,
    ("Vehicle", "HeavyEquip"): ZodBoxDetectionLabel.VEHICLE_HEAVY_EQUIP,
    ("Vehicle", "Inconclusive"): ZodBoxDetectionLabel.VEHICLE_INCONCLUSIVE,
    ("Vehicle", "Other"): ZodBoxDetectionLabel.VEHICLE_OTHER,
    ("Vehicle", "Trailer"): ZodBoxDetectionLabel.VEHICLE_TRAILER,
    ("Vehicle", "TramTrain"): ZodBoxDetectionLabel.VEHICLE_TRAM_TRAIN,
    ("Vehicle", "Truck"): ZodBoxDetectionLabel.VEHICLE_TRUCK,
    ("Vehicle", "Van"): ZodBoxDetectionLabel.VEHICLE_VAN,
    ("Vehicle", None): ZodBoxDetectionLabel.VEHICLE_UNCLEAR,
    ("VulnerableVehicle", "Bicycle"): ZodBoxDetectionLabel.VULNERABLE_VEHICLE_BICYCLE,
    ("VulnerableVehicle", "Inconclusive"): ZodBoxDetectionLabel.VULNERABLE_VEHICLE_INCONCLUSIVE,
    ("VulnerableVehicle", "Motorcycle"): ZodBoxDetectionLabel.VULNERABLE_VEHICLE_MOTORCYCLE,
    ("VulnerableVehicle", "Other"): ZodBoxDetectionLabel.VULNERABLE_VEHICLE_OTHER,
    ("VulnerableVehicle", "PersonalTransporter"): ZodBoxDetectionLabel.VULNERABLE_VEHICLE_PERSONAL_TRANSPORTER,
    ("VulnerableVehicle", "Stroller"): ZodBoxDetectionLabel.VULNERABLE_VEHICLE_STROLLER,
    ("VulnerableVehicle", "Wheelchair"): ZodBoxDetectionLabel.VULNERABLE_VEHICLE_WHEELCHAIR,
    ("VulnerableVehicle", None): ZodBoxDetectionLabel.VULNERABLE_VEHICLE_UNCLEAR,
}
