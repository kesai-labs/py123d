"""Constants of the Zenseact Open Dataset (ZOD): Frames, Sequences and Drives.

Conventions (ZOD devkit ``zod`` 0.8.0, paper arXiv:2305.02008):

- Reference ("ego") frame: ISO 8855 (x forward, y left, z up) with the origin at the center of the rear axle
  (paper, Sec. 3.2). This is the 123D IMU frame of ZOD logs.
- LiDAR: one ``.npy`` file per scan holds the points of all three Velodynes (one VLS-128, two VLP-16) in the frame of
  the VLS-128 (``Lidar.VELODYNE``), not motion compensated. ``calibration.json`` ``FC.lidar_extrinsics`` is the pose
  of that frame in the reference frame (``zod/data_classes/calibration.py``). The per-point ``timestamp`` is in
  microseconds relative to the scan time in the file name (``zod/data_classes/sensor.py``, ``LidarData.from_npy``).
- Ego motion: ``ego_motion.json`` holds 4x4 poses of the reference frame in a local frame, at UTC epoch timestamps in
  seconds (``zod/data_classes/ego_motion.py``).
- 3D boxes: ``object_detection.json`` gives center, size (length, width, height) and orientation quaternion in the
  ``Lidar.VELODYNE`` frame (``zod/anno/object.py``), for the keyframe.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np

from py123d.datatypes.detections.box_detections_metadata import BoxDetectionsSE3Metadata
from py123d.datatypes.sensors.base_camera import CameraID
from py123d.datatypes.sensors.lidar import LidarID
from py123d.datatypes.sensors.radar import RadarID
from py123d.datatypes.vehicle_state.ego_state_metadata import EgoStateSE3Metadata
from py123d.geometry import PoseSE3
from py123d.parser.registry import ZodBoxDetectionLabel

ZOD_DATASET_NAME = "zod"

# The three subsets of ZOD. The devkit reads Sequences and Drives with the same class (``ZodSequence``): drives are
# longer sequences (zod/zod_drives.py).
ZOD_FRAMES, ZOD_SEQUENCES, ZOD_DRIVES = "frames", "sequences", "drives"
ZOD_SUBSETS: Tuple[str, ...] = (ZOD_FRAMES, ZOD_SEQUENCES, ZOD_DRIVES)

# 123D split name -> (subset, key in ``trainval-<subset>-<version>.json``). Entries listed under "blacklisted" are never
# converted. The split names differ per subset because the ids of frames, sequences and drives overlap.
ZOD_SPLIT_SUBSETS: Dict[str, Tuple[str, str]] = {
    "zod_train": (ZOD_FRAMES, "train"),
    "zod_val": (ZOD_FRAMES, "val"),
    "zod-sequences_train": (ZOD_SEQUENCES, "train"),
    "zod-sequences_val": (ZOD_SEQUENCES, "val"),
    "zod-drives_train": (ZOD_DRIVES, "train"),
    "zod-drives_val": (ZOD_DRIVES, "val"),
}
ZOD_SPLITS: List[str] = list(ZOD_SPLIT_SUBSETS)
ZOD_BLACKLISTED_KEY = "blacklisted"

ZOD_VERSIONS: Tuple[str, ...] = ("full", "mini")
ZOD_TRAINVAL_FILE = "trainval-{subset}-{version}.json"  # zod/constants.py TRAINVAL_FILES

ZOD_LIDAR_NAME = "velodyne"

# Front camera: Kannala-Brandt model (calibration "camera_type": "kannala"), anonymized by blurring ("blur") or by
# deep-fake replacement of faces and plates ("dnat"), in the folder camera_front_<anonymization>.
ZOD_CAMERA_ANONYMIZATIONS: Tuple[str, ...] = ("blur", "dnat")
ZOD_CAMERA_ID = CameraID.KBCAM_F0

# Front radar of Sequences and Drives (calibration "radar_extrinsics").
ZOD_RADAR_ID = RadarID.RADAR_FRONT
ZOD_RADAR_NAME = "front"

# Custom modalities: the annotations of the keyframe without a 123D modality, and the vehicle (CAN) signals.
ZOD_ANNOTATIONS_MODALITY_ID = "zod_annotations"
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

# Points inside this box (in the VLS-128 frame: x right, y forward, z up) are returns from the ego vehicle. The devkit
# removes them by default (``zod/data_classes/sensor.py``, ``EGO_RETURNS_BOX``).
ZOD_EGO_RETURNS_BOX = np.array([[-1.5, -3.0, -1.5], [1.5, 3.0, 0.5]], dtype=np.float64)

# The ego poses of a frame start at its first scan time, while the points of that scan start about 58 ms earlier.
# Poses are extrapolated with the motion of the nearest pose interval for at most this long.
ZOD_MAX_POSE_EXTRAPOLATION_US = 100_000

# Half window of the central differences of the ego poses that give the ego velocity, acceleration and yaw rate.
ZOD_DYNAMICS_HALF_WINDOW_US = 100_000

# The ego poses of some frames have a heading far from the direction of travel (e.g. 062592 of the mini version: about
# 50 degrees, from a poor OxTS solution), which misplaces the sweeps. Such frames are reported with a warning when the
# angle between the ego x axis and the velocity exceeds this at a speed above ZOD_MIN_SPEED_FOR_SIDESLIP_MPS.
ZOD_MAX_EGO_SIDESLIP_DEG = 10.0
ZOD_MIN_SPEED_FOR_SIDESLIP_MPS = 2.0

# Boxes farther than this from the lidar are annotation errors (e.g. one pole at 1.4e16 m among the 4.6M boxes).
ZOD_MAX_BOX_RANGE_M = 500.0

# NOTE: ZOD does not publish the vehicle model or its dimensions. The values are those of a large SUV (Volvo XC90 II:
# length 4.95 m, width 1.92 m without mirrors, height 1.78 m, wheel base 2.98 m, rear overhang about 1.0 m, wheel
# radius about 0.37 m) and are an approximation. The lateral extent of the lidar returns from the ego vehicle
# (+-1.05 m in the reference frame, mirrors included) agrees with this width. The IMU frame is ZOD's reference frame,
# at the center of the rear axle.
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

# (class, type) of ``object_detection.json`` -> label. A type of None is an object of a typed class marked unclear.
ZOD_BOX_DETECTION_LABELS: Dict[Tuple[str, Optional[str]], ZodBoxDetectionLabel] = {
    ("Animal", None): ZodBoxDetectionLabel.ANIMAL,
    ("Animal", "Animal"): ZodBoxDetectionLabel.ANIMAL,
    ("DynamicBarrier", None): ZodBoxDetectionLabel.DYNAMIC_BARRIER,
    ("Inconclusive", None): ZodBoxDetectionLabel.INCONCLUSIVE,
    ("Pedestrian", None): ZodBoxDetectionLabel.PEDESTRIAN,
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

# A type not in the table above falls back to the label of its class.
ZOD_BOX_DETECTION_CLASS_FALLBACK: Dict[str, ZodBoxDetectionLabel] = {
    "Animal": ZodBoxDetectionLabel.ANIMAL,
    "DynamicBarrier": ZodBoxDetectionLabel.DYNAMIC_BARRIER,
    "Inconclusive": ZodBoxDetectionLabel.INCONCLUSIVE,
    "Pedestrian": ZodBoxDetectionLabel.PEDESTRIAN,
    "PoleObject": ZodBoxDetectionLabel.POLE_OBJECT_OTHER,
    "TrafficBeacon": ZodBoxDetectionLabel.TRAFFIC_BEACON,
    "TrafficGuide": ZodBoxDetectionLabel.TRAFFIC_GUIDE_OTHER,
    "TrafficSign": ZodBoxDetectionLabel.TRAFFIC_SIGN,
    "TrafficSignal": ZodBoxDetectionLabel.TRAFFIC_SIGNAL,
    "Vehicle": ZodBoxDetectionLabel.VEHICLE_OTHER,
    "VulnerableVehicle": ZodBoxDetectionLabel.VULNERABLE_VEHICLE_OTHER,
}
