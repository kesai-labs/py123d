from __future__ import annotations

from py123d.datatypes.detections.box_detection_label import (
    BOX_DETECTION_LABEL_REGISTRY,  # noqa: F401 — re-exported for backward compatibility
    BoxDetectionLabel,
    DefaultBoxDetectionLabel,
    register_box_detection_label,
)
from py123d.parser.roadwork4d.roadwork4d_labels import ROADWork4DBoxDetectionLabel as ROADWork4DBoxDetectionLabel


@register_box_detection_label
class AV2SensorBoxDetectionLabel(BoxDetectionLabel):
    """Argoverse 2 Sensor dataset annotation categories."""

    ANIMAL = 0
    ARTICULATED_BUS = 1
    BICYCLE = 2
    BICYCLIST = 3
    BOLLARD = 4
    BOX_TRUCK = 5
    BUS = 6
    CONSTRUCTION_BARREL = 7
    CONSTRUCTION_CONE = 8
    DOG = 9
    LARGE_VEHICLE = 10
    MESSAGE_BOARD_TRAILER = 11
    MOBILE_PEDESTRIAN_CROSSING_SIGN = 12
    MOTORCYCLE = 13
    MOTORCYCLIST = 14
    OFFICIAL_SIGNALER = 15
    PEDESTRIAN = 16
    RAILED_VEHICLE = 17
    REGULAR_VEHICLE = 18
    SCHOOL_BUS = 19
    SIGN = 20
    STOP_SIGN = 21
    STROLLER = 22
    TRAFFIC_LIGHT_TRAILER = 23
    TRUCK = 24
    TRUCK_CAB = 25
    VEHICULAR_TRAILER = 26
    WHEELCHAIR = 27
    WHEELED_DEVICE = 28
    WHEELED_RIDER = 29

    def to_default(self) -> DefaultBoxDetectionLabel:
        """Inherited, see superclass."""
        mapping = {
            AV2SensorBoxDetectionLabel.ANIMAL: DefaultBoxDetectionLabel.ANIMAL,
            AV2SensorBoxDetectionLabel.ARTICULATED_BUS: DefaultBoxDetectionLabel.VEHICLE,
            AV2SensorBoxDetectionLabel.BICYCLE: DefaultBoxDetectionLabel.TWO_WHEELER,
            AV2SensorBoxDetectionLabel.BICYCLIST: DefaultBoxDetectionLabel.PERSON,
            AV2SensorBoxDetectionLabel.BOLLARD: DefaultBoxDetectionLabel.BARRIER,
            AV2SensorBoxDetectionLabel.BOX_TRUCK: DefaultBoxDetectionLabel.VEHICLE,
            AV2SensorBoxDetectionLabel.BUS: DefaultBoxDetectionLabel.VEHICLE,
            AV2SensorBoxDetectionLabel.CONSTRUCTION_BARREL: DefaultBoxDetectionLabel.TRAFFIC_CONE,
            AV2SensorBoxDetectionLabel.CONSTRUCTION_CONE: DefaultBoxDetectionLabel.TRAFFIC_CONE,
            AV2SensorBoxDetectionLabel.DOG: DefaultBoxDetectionLabel.ANIMAL,
            AV2SensorBoxDetectionLabel.LARGE_VEHICLE: DefaultBoxDetectionLabel.VEHICLE,
            AV2SensorBoxDetectionLabel.MESSAGE_BOARD_TRAILER: DefaultBoxDetectionLabel.VEHICLE,
            AV2SensorBoxDetectionLabel.MOBILE_PEDESTRIAN_CROSSING_SIGN: DefaultBoxDetectionLabel.TRAFFIC_SIGN,
            AV2SensorBoxDetectionLabel.MOTORCYCLE: DefaultBoxDetectionLabel.TWO_WHEELER,
            AV2SensorBoxDetectionLabel.MOTORCYCLIST: DefaultBoxDetectionLabel.PERSON,
            AV2SensorBoxDetectionLabel.OFFICIAL_SIGNALER: DefaultBoxDetectionLabel.PERSON,
            AV2SensorBoxDetectionLabel.PEDESTRIAN: DefaultBoxDetectionLabel.PERSON,
            AV2SensorBoxDetectionLabel.RAILED_VEHICLE: DefaultBoxDetectionLabel.TRAIN,
            AV2SensorBoxDetectionLabel.REGULAR_VEHICLE: DefaultBoxDetectionLabel.VEHICLE,
            AV2SensorBoxDetectionLabel.SCHOOL_BUS: DefaultBoxDetectionLabel.VEHICLE,
            AV2SensorBoxDetectionLabel.SIGN: DefaultBoxDetectionLabel.TRAFFIC_SIGN,
            AV2SensorBoxDetectionLabel.STOP_SIGN: DefaultBoxDetectionLabel.TRAFFIC_SIGN,
            AV2SensorBoxDetectionLabel.STROLLER: DefaultBoxDetectionLabel.OTHER,
            AV2SensorBoxDetectionLabel.TRAFFIC_LIGHT_TRAILER: DefaultBoxDetectionLabel.VEHICLE,
            AV2SensorBoxDetectionLabel.TRUCK: DefaultBoxDetectionLabel.VEHICLE,
            AV2SensorBoxDetectionLabel.TRUCK_CAB: DefaultBoxDetectionLabel.VEHICLE,
            AV2SensorBoxDetectionLabel.VEHICULAR_TRAILER: DefaultBoxDetectionLabel.VEHICLE,
            # NOTE @DanielDauner: Separate classes for wheelchairs and wheeled rider,
            # we thus map the wheelchair to OTHER and the wheeled rider to PERSON.
            AV2SensorBoxDetectionLabel.WHEELCHAIR: DefaultBoxDetectionLabel.OTHER,
            AV2SensorBoxDetectionLabel.WHEELED_DEVICE: DefaultBoxDetectionLabel.OTHER,
            AV2SensorBoxDetectionLabel.WHEELED_RIDER: DefaultBoxDetectionLabel.PERSON,
        }
        return mapping[self]


@register_box_detection_label
class KITTI360BoxDetectionLabel(BoxDetectionLabel):
    """KITTI-360 dataset annotation categories."""

    BICYCLE = 0
    BOX = 1
    BUS = 2
    CAR = 3
    CARAVAN = 4
    LAMP = 5
    MOTORCYCLE = 6
    PERSON = 7
    POLE = 8
    RIDER = 9
    SMALLPOLE = 10
    STOP = 11
    TRAFFIC_LIGHT = 12
    TRAFFIC_SIGN = 13
    TRAILER = 14
    TRAIN = 15
    TRASH_BIN = 16
    TRUCK = 17
    VENDING_MACHINE = 18

    def to_default(self) -> DefaultBoxDetectionLabel:
        """Inherited, see superclass."""
        mapping = {
            KITTI360BoxDetectionLabel.BICYCLE: DefaultBoxDetectionLabel.TWO_WHEELER,
            KITTI360BoxDetectionLabel.BOX: DefaultBoxDetectionLabel.GENERIC_OBJECT,
            KITTI360BoxDetectionLabel.BUS: DefaultBoxDetectionLabel.VEHICLE,
            KITTI360BoxDetectionLabel.CAR: DefaultBoxDetectionLabel.VEHICLE,
            KITTI360BoxDetectionLabel.CARAVAN: DefaultBoxDetectionLabel.VEHICLE,
            KITTI360BoxDetectionLabel.LAMP: DefaultBoxDetectionLabel.GENERIC_OBJECT,
            KITTI360BoxDetectionLabel.MOTORCYCLE: DefaultBoxDetectionLabel.TWO_WHEELER,
            KITTI360BoxDetectionLabel.PERSON: DefaultBoxDetectionLabel.PERSON,
            KITTI360BoxDetectionLabel.POLE: DefaultBoxDetectionLabel.GENERIC_OBJECT,
            KITTI360BoxDetectionLabel.RIDER: DefaultBoxDetectionLabel.PERSON,
            KITTI360BoxDetectionLabel.SMALLPOLE: DefaultBoxDetectionLabel.GENERIC_OBJECT,
            KITTI360BoxDetectionLabel.STOP: DefaultBoxDetectionLabel.TRAFFIC_SIGN,
            KITTI360BoxDetectionLabel.TRAFFIC_LIGHT: DefaultBoxDetectionLabel.TRAFFIC_LIGHT,
            KITTI360BoxDetectionLabel.TRAFFIC_SIGN: DefaultBoxDetectionLabel.TRAFFIC_SIGN,
            KITTI360BoxDetectionLabel.TRAILER: DefaultBoxDetectionLabel.VEHICLE,
            KITTI360BoxDetectionLabel.TRAIN: DefaultBoxDetectionLabel.TRAIN,
            KITTI360BoxDetectionLabel.TRASH_BIN: DefaultBoxDetectionLabel.GENERIC_OBJECT,
            KITTI360BoxDetectionLabel.TRUCK: DefaultBoxDetectionLabel.VEHICLE,
            KITTI360BoxDetectionLabel.VENDING_MACHINE: DefaultBoxDetectionLabel.GENERIC_OBJECT,
        }
        return mapping[self]


@register_box_detection_label
class NuPlanBoxDetectionLabel(BoxDetectionLabel):
    """Semantic labels for nuPlan bounding box detections."""

    VEHICLE = 0
    """Includes all four or more wheeled vehicles, as well as trailers."""

    BICYCLE = 1
    """Includes bicycles, motorcycles and tricycles."""

    PEDESTRIAN = 2
    """All types of pedestrians, incl. strollers and wheelchairs."""

    TRAFFIC_CONE = 3
    """Cones that are temporarily placed to control the flow of traffic."""

    BARRIER = 4
    """Solid barriers that can be either temporary or permanent."""

    CZONE_SIGN = 5
    """Temporary signs that indicate construction zones."""

    GENERIC_OBJECT = 6
    """Animals, debris, pushable/pullable objects, permanent poles."""

    def to_default(self) -> DefaultBoxDetectionLabel:
        """Inherited, see superclass."""
        mapping = {
            NuPlanBoxDetectionLabel.VEHICLE: DefaultBoxDetectionLabel.VEHICLE,
            NuPlanBoxDetectionLabel.BICYCLE: DefaultBoxDetectionLabel.TWO_WHEELER,
            NuPlanBoxDetectionLabel.PEDESTRIAN: DefaultBoxDetectionLabel.PERSON,
            NuPlanBoxDetectionLabel.TRAFFIC_CONE: DefaultBoxDetectionLabel.TRAFFIC_CONE,
            NuPlanBoxDetectionLabel.BARRIER: DefaultBoxDetectionLabel.BARRIER,
            NuPlanBoxDetectionLabel.CZONE_SIGN: DefaultBoxDetectionLabel.TRAFFIC_SIGN,
            NuPlanBoxDetectionLabel.GENERIC_OBJECT: DefaultBoxDetectionLabel.GENERIC_OBJECT,
        }
        return mapping[self]


@register_box_detection_label
class NureasoningBoxDetectionLabel(BoxDetectionLabel):
    """Semantic labels for nuReasoning bounding box detections.

    nuReasoning does not publish an object taxonomy. The labels are the category strings observed in
    the released annotations, plus the ones the devkit lists. Categories outside this list fall back
    to :attr:`OTHER_OTHER` during conversion.
    """

    VEHICLE_CAR = 0
    """Cars and other four-or-more wheeled vehicles."""

    VEHICLE_PERSONAL_MOBILITY_BYCICLE = 1
    """Bicycles, motorcycles and other personal mobility devices."""

    HUMAN = 2
    """Humans / vulnerable road users."""

    OTHER_TRAFFICCONE = 3
    """Cones temporarily placed to control the flow of traffic."""

    OTHER_TEMPORARY_TRAFFICSIGN = 4
    """Temporary traffic signs (e.g. construction-zone signage)."""

    OTHER_OTHER = 5
    """Catch-all for uncategorized / miscellaneous objects."""

    VEHICLE_DOOR = 6
    """Vehicle doors (e.g. an opened car door)."""

    VEHICLE_TRUCK = 7
    """Trucks."""

    VEHICLE_BUS = 8
    """Buses."""

    VEHICLE_MOTORCYCLE = 9
    """Motorcycles."""

    VEHICLE_BICYCLE = 10
    """Bicycles."""

    HUMAN_PEDESTRIAN = 11
    """Pedestrians."""

    CONSTRUCTION_TRAFFIC_CONE = 12
    """Construction-zone traffic cones."""

    CONSTRUCTION_ZONE_AREA = 13
    """Extent of a construction zone. An area box (often 100 m or longer), not a physical object."""

    VEHICLE_CONSTRUCTION = 14
    """Construction vehicles."""

    VEHICLE_EMERGENCY = 15
    """Emergency vehicles."""

    VEHICLE_TRAILER = 16
    """Trailers."""

    ANIMAL = 17
    """Animals."""

    def to_default(self) -> DefaultBoxDetectionLabel:
        """Inherited, see superclass."""
        mapping = {
            NureasoningBoxDetectionLabel.VEHICLE_CAR: DefaultBoxDetectionLabel.VEHICLE,
            NureasoningBoxDetectionLabel.VEHICLE_PERSONAL_MOBILITY_BYCICLE: DefaultBoxDetectionLabel.TWO_WHEELER,
            NureasoningBoxDetectionLabel.HUMAN: DefaultBoxDetectionLabel.PERSON,
            NureasoningBoxDetectionLabel.OTHER_TRAFFICCONE: DefaultBoxDetectionLabel.TRAFFIC_CONE,
            NureasoningBoxDetectionLabel.OTHER_TEMPORARY_TRAFFICSIGN: DefaultBoxDetectionLabel.TRAFFIC_SIGN,
            NureasoningBoxDetectionLabel.OTHER_OTHER: DefaultBoxDetectionLabel.GENERIC_OBJECT,
            NureasoningBoxDetectionLabel.VEHICLE_DOOR: DefaultBoxDetectionLabel.GENERIC_OBJECT,
            NureasoningBoxDetectionLabel.VEHICLE_TRUCK: DefaultBoxDetectionLabel.VEHICLE,
            NureasoningBoxDetectionLabel.VEHICLE_BUS: DefaultBoxDetectionLabel.VEHICLE,
            NureasoningBoxDetectionLabel.VEHICLE_MOTORCYCLE: DefaultBoxDetectionLabel.TWO_WHEELER,
            NureasoningBoxDetectionLabel.VEHICLE_BICYCLE: DefaultBoxDetectionLabel.TWO_WHEELER,
            NureasoningBoxDetectionLabel.HUMAN_PEDESTRIAN: DefaultBoxDetectionLabel.PERSON,
            NureasoningBoxDetectionLabel.CONSTRUCTION_TRAFFIC_CONE: DefaultBoxDetectionLabel.TRAFFIC_CONE,
            NureasoningBoxDetectionLabel.CONSTRUCTION_ZONE_AREA: DefaultBoxDetectionLabel.OTHER,
            NureasoningBoxDetectionLabel.VEHICLE_CONSTRUCTION: DefaultBoxDetectionLabel.VEHICLE,
            NureasoningBoxDetectionLabel.VEHICLE_EMERGENCY: DefaultBoxDetectionLabel.VEHICLE,
            NureasoningBoxDetectionLabel.VEHICLE_TRAILER: DefaultBoxDetectionLabel.VEHICLE,
            NureasoningBoxDetectionLabel.ANIMAL: DefaultBoxDetectionLabel.ANIMAL,
        }
        return mapping[self]


@register_box_detection_label
class NuScenesBoxDetectionLabel(BoxDetectionLabel):
    """
    Semantic labels for nuScenes bounding box detections.
    [1] https://github.com/nutonomy/nuscenes-devkit/blob/master/docs/instructions_nuscenes.md#labels
    """

    VEHICLE_CAR = 0
    VEHICLE_TRUCK = 1
    VEHICLE_BUS_BENDY = 2
    VEHICLE_BUS_RIGID = 3
    VEHICLE_CONSTRUCTION = 4
    VEHICLE_EMERGENCY_AMBULANCE = 5
    VEHICLE_EMERGENCY_POLICE = 6
    VEHICLE_TRAILER = 7
    VEHICLE_BICYCLE = 8
    VEHICLE_MOTORCYCLE = 9
    HUMAN_PEDESTRIAN_ADULT = 10
    HUMAN_PEDESTRIAN_CHILD = 11
    HUMAN_PEDESTRIAN_CONSTRUCTION_WORKER = 12
    HUMAN_PEDESTRIAN_PERSONAL_MOBILITY = 13
    HUMAN_PEDESTRIAN_POLICE_OFFICER = 14
    HUMAN_PEDESTRIAN_STROLLER = 15
    HUMAN_PEDESTRIAN_WHEELCHAIR = 16
    MOVABLE_OBJECT_TRAFFICCONE = 17
    MOVABLE_OBJECT_BARRIER = 18
    MOVABLE_OBJECT_PUSHABLE_PULLABLE = 19
    MOVABLE_OBJECT_DEBRIS = 20
    STATIC_OBJECT_BICYCLE_RACK = 21
    ANIMAL = 22

    def to_default(self):
        """Inherited, see superclass."""
        mapping = {
            NuScenesBoxDetectionLabel.VEHICLE_CAR: DefaultBoxDetectionLabel.VEHICLE,
            NuScenesBoxDetectionLabel.VEHICLE_TRUCK: DefaultBoxDetectionLabel.VEHICLE,
            NuScenesBoxDetectionLabel.VEHICLE_BUS_BENDY: DefaultBoxDetectionLabel.VEHICLE,
            NuScenesBoxDetectionLabel.VEHICLE_BUS_RIGID: DefaultBoxDetectionLabel.VEHICLE,
            NuScenesBoxDetectionLabel.VEHICLE_CONSTRUCTION: DefaultBoxDetectionLabel.VEHICLE,
            NuScenesBoxDetectionLabel.VEHICLE_EMERGENCY_AMBULANCE: DefaultBoxDetectionLabel.VEHICLE,
            NuScenesBoxDetectionLabel.VEHICLE_EMERGENCY_POLICE: DefaultBoxDetectionLabel.VEHICLE,
            NuScenesBoxDetectionLabel.VEHICLE_TRAILER: DefaultBoxDetectionLabel.VEHICLE,
            NuScenesBoxDetectionLabel.VEHICLE_BICYCLE: DefaultBoxDetectionLabel.TWO_WHEELER,
            NuScenesBoxDetectionLabel.VEHICLE_MOTORCYCLE: DefaultBoxDetectionLabel.TWO_WHEELER,
            NuScenesBoxDetectionLabel.HUMAN_PEDESTRIAN_ADULT: DefaultBoxDetectionLabel.PERSON,
            NuScenesBoxDetectionLabel.HUMAN_PEDESTRIAN_CHILD: DefaultBoxDetectionLabel.PERSON,
            NuScenesBoxDetectionLabel.HUMAN_PEDESTRIAN_CONSTRUCTION_WORKER: DefaultBoxDetectionLabel.PERSON,
            NuScenesBoxDetectionLabel.HUMAN_PEDESTRIAN_PERSONAL_MOBILITY: DefaultBoxDetectionLabel.PERSON,
            NuScenesBoxDetectionLabel.HUMAN_PEDESTRIAN_POLICE_OFFICER: DefaultBoxDetectionLabel.PERSON,
            NuScenesBoxDetectionLabel.HUMAN_PEDESTRIAN_STROLLER: DefaultBoxDetectionLabel.PERSON,
            NuScenesBoxDetectionLabel.HUMAN_PEDESTRIAN_WHEELCHAIR: DefaultBoxDetectionLabel.PERSON,
            NuScenesBoxDetectionLabel.MOVABLE_OBJECT_TRAFFICCONE: DefaultBoxDetectionLabel.TRAFFIC_CONE,
            NuScenesBoxDetectionLabel.MOVABLE_OBJECT_BARRIER: DefaultBoxDetectionLabel.BARRIER,
            NuScenesBoxDetectionLabel.MOVABLE_OBJECT_PUSHABLE_PULLABLE: DefaultBoxDetectionLabel.GENERIC_OBJECT,
            NuScenesBoxDetectionLabel.MOVABLE_OBJECT_DEBRIS: DefaultBoxDetectionLabel.GENERIC_OBJECT,
            NuScenesBoxDetectionLabel.STATIC_OBJECT_BICYCLE_RACK: DefaultBoxDetectionLabel.GENERIC_OBJECT,
            NuScenesBoxDetectionLabel.ANIMAL: DefaultBoxDetectionLabel.ANIMAL,
        }
        return mapping[self]


@register_box_detection_label
class PandasetBoxDetectionLabel(BoxDetectionLabel):
    """
    Semantic labels for Pandaset bounding box detections, see [1]_

    References
    ----------
    .. [1] https://github.com/scaleapi/pandaset-devkit/blob/master/docs/annotation_instructions_cuboids.pdf
    """

    ANIMALS_BIRD = 0
    ANIMALS_OTHER = 1
    BICYCLE = 2
    BUS = 3
    CAR = 4
    CONES = 5
    CONSTRUCTION_SIGNS = 6
    EMERGENCY_VEHICLE = 7
    MEDIUM_SIZED_TRUCK = 8
    MOTORCYCLE = 9
    MOTORIZED_SCOOTER = 10
    OTHER_VEHICLE_CONSTRUCTION_VEHICLE = 11
    OTHER_VEHICLE_PEDICAB = 12
    OTHER_VEHICLE_UNCOMMON = 13
    PEDESTRIAN = 14
    PEDESTRIAN_WITH_OBJECT = 15
    PERSONAL_MOBILITY_DEVICE = 16
    PICKUP_TRUCK = 17
    PYLONS = 18
    ROAD_BARRIERS = 19
    ROLLING_CONTAINERS = 20
    SEMI_TRUCK = 21
    SIGNS = 22
    TEMPORARY_CONSTRUCTION_BARRIERS = 23
    TOWED_OBJECT = 24
    TRAIN = 25
    TRAM_SUBWAY = 26

    def to_default(self) -> DefaultBoxDetectionLabel:
        """Inherited, see superclass."""
        mapping = {
            PandasetBoxDetectionLabel.ANIMALS_BIRD: DefaultBoxDetectionLabel.ANIMAL,
            PandasetBoxDetectionLabel.ANIMALS_OTHER: DefaultBoxDetectionLabel.ANIMAL,
            PandasetBoxDetectionLabel.BICYCLE: DefaultBoxDetectionLabel.TWO_WHEELER,
            PandasetBoxDetectionLabel.BUS: DefaultBoxDetectionLabel.VEHICLE,
            PandasetBoxDetectionLabel.CAR: DefaultBoxDetectionLabel.VEHICLE,
            PandasetBoxDetectionLabel.CONES: DefaultBoxDetectionLabel.TRAFFIC_CONE,
            PandasetBoxDetectionLabel.CONSTRUCTION_SIGNS: DefaultBoxDetectionLabel.TRAFFIC_SIGN,
            PandasetBoxDetectionLabel.EMERGENCY_VEHICLE: DefaultBoxDetectionLabel.VEHICLE,
            PandasetBoxDetectionLabel.MEDIUM_SIZED_TRUCK: DefaultBoxDetectionLabel.VEHICLE,
            PandasetBoxDetectionLabel.MOTORCYCLE: DefaultBoxDetectionLabel.TWO_WHEELER,
            PandasetBoxDetectionLabel.MOTORIZED_SCOOTER: DefaultBoxDetectionLabel.TWO_WHEELER,
            PandasetBoxDetectionLabel.OTHER_VEHICLE_CONSTRUCTION_VEHICLE: DefaultBoxDetectionLabel.VEHICLE,
            PandasetBoxDetectionLabel.OTHER_VEHICLE_PEDICAB: DefaultBoxDetectionLabel.VEHICLE,
            PandasetBoxDetectionLabel.OTHER_VEHICLE_UNCOMMON: DefaultBoxDetectionLabel.VEHICLE,
            PandasetBoxDetectionLabel.PEDESTRIAN: DefaultBoxDetectionLabel.PERSON,
            PandasetBoxDetectionLabel.PEDESTRIAN_WITH_OBJECT: DefaultBoxDetectionLabel.PERSON,
            PandasetBoxDetectionLabel.PERSONAL_MOBILITY_DEVICE: DefaultBoxDetectionLabel.OTHER,
            PandasetBoxDetectionLabel.PICKUP_TRUCK: DefaultBoxDetectionLabel.VEHICLE,
            PandasetBoxDetectionLabel.PYLONS: DefaultBoxDetectionLabel.TRAFFIC_CONE,
            PandasetBoxDetectionLabel.ROAD_BARRIERS: DefaultBoxDetectionLabel.BARRIER,
            PandasetBoxDetectionLabel.ROLLING_CONTAINERS: DefaultBoxDetectionLabel.GENERIC_OBJECT,
            PandasetBoxDetectionLabel.SEMI_TRUCK: DefaultBoxDetectionLabel.VEHICLE,
            PandasetBoxDetectionLabel.SIGNS: DefaultBoxDetectionLabel.TRAFFIC_SIGN,
            PandasetBoxDetectionLabel.TEMPORARY_CONSTRUCTION_BARRIERS: DefaultBoxDetectionLabel.BARRIER,
            PandasetBoxDetectionLabel.TOWED_OBJECT: DefaultBoxDetectionLabel.VEHICLE,
            PandasetBoxDetectionLabel.TRAIN: DefaultBoxDetectionLabel.TRAIN,
            PandasetBoxDetectionLabel.TRAM_SUBWAY: DefaultBoxDetectionLabel.TRAIN,
        }
        return mapping[self]


@register_box_detection_label
class WODPerceptionBoxDetectionLabel(BoxDetectionLabel):
    """
    Semantic labels if bounding box detections in the WOD-Perception dataset, see [1]_ [2]_.

    References
    ----------
    .. [1] https://github.com/waymo-research/waymo-open-dataset/blob/master/docs/labeling_specifications.md
    .. [2] https://github.com/waymo-research/waymo-open-dataset/blob/master/src/waymo_open_dataset/label.proto#L63-L69
    """

    TYPE_UNKNOWN = 0
    TYPE_VEHICLE = 1
    TYPE_PEDESTRIAN = 2
    TYPE_SIGN = 3
    TYPE_CYCLIST = 4

    def to_default(self) -> DefaultBoxDetectionLabel:
        """Inherited, see superclass."""
        mapping = {
            WODPerceptionBoxDetectionLabel.TYPE_UNKNOWN: DefaultBoxDetectionLabel.OTHER,
            WODPerceptionBoxDetectionLabel.TYPE_VEHICLE: DefaultBoxDetectionLabel.VEHICLE,
            WODPerceptionBoxDetectionLabel.TYPE_PEDESTRIAN: DefaultBoxDetectionLabel.PERSON,
            WODPerceptionBoxDetectionLabel.TYPE_SIGN: DefaultBoxDetectionLabel.TRAFFIC_SIGN,
            WODPerceptionBoxDetectionLabel.TYPE_CYCLIST: DefaultBoxDetectionLabel.TWO_WHEELER,
        }
        return mapping[self]


@register_box_detection_label
class WODMotionBoxDetectionLabel(BoxDetectionLabel):
    """
    Semantic labels if bounding box detections in the WOD-Motion dataset, see [1]_.

    References
    ----------
    .. [1] https://github.com/waymo-research/waymo-open-dataset/blob/master/src/waymo_open_dataset/protos/scenario.proto#L56-L62
    """

    TYPE_UNSET = 0
    TYPE_VEHICLE = 1
    TYPE_PEDESTRIAN = 2
    TYPE_CYCLIST = 3
    TYPE_OTHER = 4

    def to_default(self) -> DefaultBoxDetectionLabel:
        """Inherited, see superclass."""
        mapping = {
            WODMotionBoxDetectionLabel.TYPE_UNSET: DefaultBoxDetectionLabel.OTHER,
            WODMotionBoxDetectionLabel.TYPE_VEHICLE: DefaultBoxDetectionLabel.VEHICLE,
            WODMotionBoxDetectionLabel.TYPE_PEDESTRIAN: DefaultBoxDetectionLabel.PERSON,
            WODMotionBoxDetectionLabel.TYPE_OTHER: DefaultBoxDetectionLabel.OTHER,
            WODMotionBoxDetectionLabel.TYPE_CYCLIST: DefaultBoxDetectionLabel.TWO_WHEELER,
        }
        return mapping[self]


@register_box_detection_label
class PhysicalAIAVBoxDetectionLabel(BoxDetectionLabel):
    """Semantic labels for Physical AI AV dataset obstacle detections (auto-labeled).

    Matches the 12 dynamic object classes documented in the NVlabs physical_ai_av wiki:
    https://github.com/NVlabs/physical_ai_av/wiki/5.-Machine-Labels-(Coming-Soon)
    """

    AUTOMOBILE = 0
    PERSON = 1
    BUS = 2
    HEAVY_TRUCK = 3
    OTHER_VEHICLE = 4
    PROTRUDING_OBJECT = 5
    RIDER = 6
    STROLLER = 7
    TRAILER = 8
    ANIMAL = 9
    TRAIN_OR_TRAM_CAR = 10
    TROLLEY_BUS = 11

    def to_default(self) -> DefaultBoxDetectionLabel:
        """Inherited, see superclass."""
        mapping = {
            PhysicalAIAVBoxDetectionLabel.AUTOMOBILE: DefaultBoxDetectionLabel.VEHICLE,
            PhysicalAIAVBoxDetectionLabel.PERSON: DefaultBoxDetectionLabel.PERSON,
            PhysicalAIAVBoxDetectionLabel.BUS: DefaultBoxDetectionLabel.VEHICLE,
            PhysicalAIAVBoxDetectionLabel.HEAVY_TRUCK: DefaultBoxDetectionLabel.VEHICLE,
            PhysicalAIAVBoxDetectionLabel.OTHER_VEHICLE: DefaultBoxDetectionLabel.VEHICLE,
            PhysicalAIAVBoxDetectionLabel.PROTRUDING_OBJECT: DefaultBoxDetectionLabel.GENERIC_OBJECT,
            # NOTE @DanielDauner: The rider class includes the vehicle (e.g. bicycle),
            # we thus map to TWO_WHEELER instead of PERSON.
            PhysicalAIAVBoxDetectionLabel.RIDER: DefaultBoxDetectionLabel.TWO_WHEELER,
            PhysicalAIAVBoxDetectionLabel.STROLLER: DefaultBoxDetectionLabel.OTHER,
            PhysicalAIAVBoxDetectionLabel.TRAILER: DefaultBoxDetectionLabel.VEHICLE,
            PhysicalAIAVBoxDetectionLabel.ANIMAL: DefaultBoxDetectionLabel.ANIMAL,
            PhysicalAIAVBoxDetectionLabel.TRAIN_OR_TRAM_CAR: DefaultBoxDetectionLabel.TRAIN,
            PhysicalAIAVBoxDetectionLabel.TROLLEY_BUS: DefaultBoxDetectionLabel.VEHICLE,
        }
        return mapping[self]


@register_box_detection_label
class GriffinBoxDetectionLabel(BoxDetectionLabel):
    """Griffin (aerial-ground cooperative) dataset annotation categories.

    Griffin annotates dynamic traffic participants with CARLA-derived semantic
    types. The official benchmark collapses these into three evaluation classes
    (``car``, ``bicycle``, ``pedestrian``); we keep the native granularity here
    and map down to :class:`DefaultBoxDetectionLabel` in :meth:`to_default`.

    Category collapsing follows ``obj_type_mapping`` in the official converter.
    See Wang et al., "Griffin: Aerial-Ground Cooperative Detection and Tracking
    Dataset and Benchmark", arXiv preprint 2503.06983 (2025), and the
    official toolkit (https://github.com/wang-jh18-SVM/Griffin).
    """

    PEDESTRIAN = 0
    CAR = 1
    TRUCK = 2
    BUS = 3
    MOTORCYCLE = 4
    BICYCLE = 5

    def to_default(self) -> DefaultBoxDetectionLabel:
        """Inherited, see superclass."""
        mapping = {
            GriffinBoxDetectionLabel.PEDESTRIAN: DefaultBoxDetectionLabel.PERSON,
            GriffinBoxDetectionLabel.CAR: DefaultBoxDetectionLabel.VEHICLE,
            GriffinBoxDetectionLabel.TRUCK: DefaultBoxDetectionLabel.VEHICLE,
            GriffinBoxDetectionLabel.BUS: DefaultBoxDetectionLabel.VEHICLE,
            GriffinBoxDetectionLabel.MOTORCYCLE: DefaultBoxDetectionLabel.TWO_WHEELER,
            GriffinBoxDetectionLabel.BICYCLE: DefaultBoxDetectionLabel.TWO_WHEELER,
        }
        return mapping[self]


@register_box_detection_label
class OnceBoxDetectionLabel(BoxDetectionLabel):
    """
    Semantic labels for ONCE bounding box detections, see [1]_

    References
    ----------
    .. [1] https://once-for-auto-driving.github.io/documentation.html
    """

    CAR = 0
    TRUCK = 1
    BUS = 2
    PEDESTRIAN = 3
    CYCLIST = 4

    def to_default(self) -> DefaultBoxDetectionLabel:
        """Inherited, see superclass."""
        mapping = {
            OnceBoxDetectionLabel.CAR: DefaultBoxDetectionLabel.VEHICLE,
            OnceBoxDetectionLabel.TRUCK: DefaultBoxDetectionLabel.VEHICLE,
            OnceBoxDetectionLabel.BUS: DefaultBoxDetectionLabel.VEHICLE,
            OnceBoxDetectionLabel.PEDESTRIAN: DefaultBoxDetectionLabel.PERSON,
            OnceBoxDetectionLabel.CYCLIST: DefaultBoxDetectionLabel.TWO_WHEELER,
        }
        return mapping[self]


@register_box_detection_label
class ShiftsBoxDetectionLabel(BoxDetectionLabel):
    """
    Semantic labels of bounding box detections in the Shifts vehicle motion prediction dataset, see [1]_.

    References
    ----------
    .. [1] https://github.com/Shifts-Project/shifts/blob/main/sdc/ysdc_dataset_api/proto/dataset.proto
    """

    VEHICLE = 0
    PEDESTRIAN = 1

    def to_default(self) -> DefaultBoxDetectionLabel:
        """Inherited, see superclass."""
        mapping = {
            ShiftsBoxDetectionLabel.VEHICLE: DefaultBoxDetectionLabel.VEHICLE,
            ShiftsBoxDetectionLabel.PEDESTRIAN: DefaultBoxDetectionLabel.PERSON,
        }
        return mapping[self]


@register_box_detection_label
class ZodBoxDetectionLabel(BoxDetectionLabel):
    """
    Semantic labels of the 3D and 2D boxes of the Zenseact Open Dataset (ZOD), see [1]_, [2]_ and [3]_.

    ZOD annotates a class and, for some classes, a type (``properties.class`` and ``properties.type`` of
    ``object_detection.json``). The labels are the (class, type) pairs found in the 3D boxes of all 100k frames.
    ``*_UNCLEAR`` labels are the objects of a typed class that the annotators marked ``unclear``; these carry no type.
    ``INCONCLUSIVE`` is the class ``Inconclusive`` (objects whose class could not be determined).

    The ``TRAFFIC_SIGN_*`` labels are the 156 classes of the traffic sign annotations (``traffic_signs.json``, 2D boxes
    only), with the value 40 plus the class index of the devkit [3]_, and 39 for the signs marked unclear.

    References
    ----------
    .. [1] https://arxiv.org/abs/2305.02008 (supplementary material, annotation taxonomy)
    .. [2] https://github.com/zenseact/zod/blob/main/zod/anno/object.py
    .. [3] https://github.com/zenseact/zod/blob/main/zod/anno/tsr/class_map.py
    """

    ANIMAL = 0
    DYNAMIC_BARRIER = 1
    INCONCLUSIVE = 2
    PEDESTRIAN = 3
    POLE_OBJECT_INCONCLUSIVE = 4
    POLE_OBJECT_LAMP_POLE = 5
    POLE_OBJECT_LANDMARK_POLE = 6
    POLE_OBJECT_LARGE_LANDMARK_POLE = 7
    POLE_OBJECT_OTHER = 8
    POLE_OBJECT_PILLAR = 9
    POLE_OBJECT_UNCLEAR = 10
    TRAFFIC_BEACON = 11
    TRAFFIC_GUIDE_ATTENTION = 12
    TRAFFIC_GUIDE_BOLLARD = 13
    TRAFFIC_GUIDE_INCONCLUSIVE = 14
    TRAFFIC_GUIDE_OTHER = 15
    TRAFFIC_GUIDE_REFLECTOR = 16
    TRAFFIC_GUIDE_SNOW_MARKER = 17
    TRAFFIC_GUIDE_UNCLEAR = 18
    TRAFFIC_SIGN = 19
    TRAFFIC_SIGNAL = 20
    VEHICLE_BUS = 21
    VEHICLE_CAR = 22
    VEHICLE_HEAVY_EQUIP = 23
    VEHICLE_INCONCLUSIVE = 24
    VEHICLE_OTHER = 25
    VEHICLE_TRAILER = 26
    VEHICLE_TRAM_TRAIN = 27
    VEHICLE_TRUCK = 28
    VEHICLE_UNCLEAR = 29
    VEHICLE_VAN = 30
    VULNERABLE_VEHICLE_BICYCLE = 31
    VULNERABLE_VEHICLE_INCONCLUSIVE = 32
    VULNERABLE_VEHICLE_MOTORCYCLE = 33
    VULNERABLE_VEHICLE_OTHER = 34
    VULNERABLE_VEHICLE_PERSONAL_TRANSPORTER = 35
    VULNERABLE_VEHICLE_STROLLER = 36
    VULNERABLE_VEHICLE_UNCLEAR = 37
    VULNERABLE_VEHICLE_WHEELCHAIR = 38
    TRAFFIC_SIGN_UNCLEAR = 39
    TRAFFIC_SIGN_NOT_LISTED = 40
    TRAFFIC_SIGN_INDICATION_CAMERA_SURVEILLANCE = 41
    TRAFFIC_SIGN_MANDATORY_PASS_ON_EITHER_SIDE = 42
    TRAFFIC_SIGN_MANDATORY_PASS_ON_THIS_SIDE_LEFT = 43
    TRAFFIC_SIGN_MANDATORY_PASS_ON_THIS_SIDE_RIGHT = 44
    TRAFFIC_SIGN_MANDATORY_PROCEED_STRAIGHT = 45
    TRAFFIC_SIGN_MANDATORY_PROCEED_STRAIGHT_OR_TURN_RIGHT = 46
    TRAFFIC_SIGN_MANDATORY_PROCEED_STRAIGHT_OR_TURN_LEFT = 47
    TRAFFIC_SIGN_MANDATORY_ROUNDABOUT = 48
    TRAFFIC_SIGN_MANDATORY_TURN_AHEAD = 49
    TRAFFIC_SIGN_MANDATORY_TURN_LEFT = 50
    TRAFFIC_SIGN_MANDATORY_TURN_LEFT_AHEAD = 51
    TRAFFIC_SIGN_MANDATORY_TURN_RIGHT = 52
    TRAFFIC_SIGN_MANDATORY_TURN_RIGHT_AHEAD = 53
    TRAFFIC_SIGN_PRIORITY_GIVE_WAY_ONCOMING = 54
    TRAFFIC_SIGN_PRIORITY_GIVE_WAY = 55
    TRAFFIC_SIGN_PRIORITY_PRIORITY_ROAD_BEGIN = 56
    TRAFFIC_SIGN_PRIORITY_PRIORITY_ROAD_END = 57
    TRAFFIC_SIGN_PRIORITY_PRIO_OVER_ONCOMING = 58
    TRAFFIC_SIGN_PRIORITY_STOP = 59
    TRAFFIC_SIGN_PROHIBITORY_MAXIMUM_SPEED_LIMIT_5_END = 60
    TRAFFIC_SIGN_PROHIBITORY_MAXIMUM_SPEED_LIMIT_5_BEGIN = 61
    TRAFFIC_SIGN_PROHIBITORY_MAXIMUM_SPEED_LIMIT_10_END = 62
    TRAFFIC_SIGN_PROHIBITORY_MAXIMUM_SPEED_LIMIT_10_BEGIN = 63
    TRAFFIC_SIGN_PROHIBITORY_MAXIMUM_SPEED_LIMIT_15_END = 64
    TRAFFIC_SIGN_PROHIBITORY_MAXIMUM_SPEED_LIMIT_15_BEGIN = 65
    TRAFFIC_SIGN_PROHIBITORY_MAXIMUM_SPEED_LIMIT_20_BEGIN = 66
    TRAFFIC_SIGN_PROHIBITORY_MAXIMUM_SPEED_LIMIT_20_END = 67
    TRAFFIC_SIGN_PROHIBITORY_MAXIMUM_SPEED_LIMIT_25_END = 68
    TRAFFIC_SIGN_PROHIBITORY_MAXIMUM_SPEED_LIMIT_25_BEGIN = 69
    TRAFFIC_SIGN_PROHIBITORY_MAXIMUM_SPEED_LIMIT_30_END = 70
    TRAFFIC_SIGN_PROHIBITORY_MAXIMUM_SPEED_LIMIT_30_BEGIN = 71
    TRAFFIC_SIGN_PROHIBITORY_MAXIMUM_SPEED_LIMIT_35_END = 72
    TRAFFIC_SIGN_PROHIBITORY_MAXIMUM_SPEED_LIMIT_35_BEGIN = 73
    TRAFFIC_SIGN_PROHIBITORY_MAXIMUM_SPEED_LIMIT_40_END = 74
    TRAFFIC_SIGN_PROHIBITORY_MAXIMUM_SPEED_LIMIT_40_BEGIN = 75
    TRAFFIC_SIGN_PROHIBITORY_MAXIMUM_SPEED_LIMIT_45_END = 76
    TRAFFIC_SIGN_PROHIBITORY_MAXIMUM_SPEED_LIMIT_45_BEGIN = 77
    TRAFFIC_SIGN_PROHIBITORY_MAXIMUM_SPEED_LIMIT_50_BEGIN = 78
    TRAFFIC_SIGN_PROHIBITORY_MAXIMUM_SPEED_LIMIT_50_END = 79
    TRAFFIC_SIGN_PROHIBITORY_MAXIMUM_SPEED_LIMIT_55_BEGIN = 80
    TRAFFIC_SIGN_PROHIBITORY_MAXIMUM_SPEED_LIMIT_55_END = 81
    TRAFFIC_SIGN_PROHIBITORY_MAXIMUM_SPEED_LIMIT_60_BEGIN = 82
    TRAFFIC_SIGN_PROHIBITORY_MAXIMUM_SPEED_LIMIT_60_END = 83
    TRAFFIC_SIGN_PROHIBITORY_MAXIMUM_SPEED_LIMIT_65_BEGIN = 84
    TRAFFIC_SIGN_PROHIBITORY_MAXIMUM_SPEED_LIMIT_65_END = 85
    TRAFFIC_SIGN_PROHIBITORY_MAXIMUM_SPEED_LIMIT_70_BEGIN = 86
    TRAFFIC_SIGN_PROHIBITORY_MAXIMUM_SPEED_LIMIT_70_END = 87
    TRAFFIC_SIGN_PROHIBITORY_MAXIMUM_SPEED_LIMIT_75_END = 88
    TRAFFIC_SIGN_PROHIBITORY_MAXIMUM_SPEED_LIMIT_75_BEGIN = 89
    TRAFFIC_SIGN_PROHIBITORY_MAXIMUM_SPEED_LIMIT_80_BEGIN = 90
    TRAFFIC_SIGN_PROHIBITORY_MAXIMUM_SPEED_LIMIT_80_END = 91
    TRAFFIC_SIGN_PROHIBITORY_MAXIMUM_SPEED_LIMIT_85_BEGIN = 92
    TRAFFIC_SIGN_PROHIBITORY_MAXIMUM_SPEED_LIMIT_85_END = 93
    TRAFFIC_SIGN_PROHIBITORY_MAXIMUM_SPEED_LIMIT_90_BEGIN = 94
    TRAFFIC_SIGN_PROHIBITORY_MAXIMUM_SPEED_LIMIT_90_END = 95
    TRAFFIC_SIGN_PROHIBITORY_MAXIMUM_SPEED_LIMIT_95_BEGIN = 96
    TRAFFIC_SIGN_PROHIBITORY_MAXIMUM_SPEED_LIMIT_95_END = 97
    TRAFFIC_SIGN_PROHIBITORY_MAXIMUM_SPEED_LIMIT_100_END = 98
    TRAFFIC_SIGN_PROHIBITORY_MAXIMUM_SPEED_LIMIT_100_BEGIN = 99
    TRAFFIC_SIGN_PROHIBITORY_MAXIMUM_SPEED_LIMIT_105_END = 100
    TRAFFIC_SIGN_PROHIBITORY_MAXIMUM_SPEED_LIMIT_105_BEGIN = 101
    TRAFFIC_SIGN_PROHIBITORY_MAXIMUM_SPEED_LIMIT_110_END = 102
    TRAFFIC_SIGN_PROHIBITORY_MAXIMUM_SPEED_LIMIT_110_BEGIN = 103
    TRAFFIC_SIGN_PROHIBITORY_MAXIMUM_SPEED_LIMIT_115_BEGIN = 104
    TRAFFIC_SIGN_PROHIBITORY_MAXIMUM_SPEED_LIMIT_115_END = 105
    TRAFFIC_SIGN_PROHIBITORY_MAXIMUM_SPEED_LIMIT_120_END = 106
    TRAFFIC_SIGN_PROHIBITORY_MAXIMUM_SPEED_LIMIT_120_BEGIN = 107
    TRAFFIC_SIGN_PROHIBITORY_MAXIMUM_SPEED_LIMIT_125_BEGIN = 108
    TRAFFIC_SIGN_PROHIBITORY_MAXIMUM_SPEED_LIMIT_125_END = 109
    TRAFFIC_SIGN_PROHIBITORY_MAXIMUM_SPEED_LIMIT_130_END = 110
    TRAFFIC_SIGN_PROHIBITORY_MAXIMUM_SPEED_LIMIT_130_BEGIN = 111
    TRAFFIC_SIGN_PROHIBITORY_NO_ENTRY = 112
    TRAFFIC_SIGN_PROHIBITORY_NO_OVERTAKING_BEGIN = 113
    TRAFFIC_SIGN_PROHIBITORY_NO_OVERTAKING_END = 114
    TRAFFIC_SIGN_PROHIBITORY_NO_PARKING = 115
    TRAFFIC_SIGN_PROHIBITORY_NO_STOPPING = 116
    TRAFFIC_SIGN_PROHIBITORY_NO_TURN = 117
    TRAFFIC_SIGN_PROHIBITORY_NO_UTURN = 118
    TRAFFIC_SIGN_PROHIBITORY_ROAD_CLOSED = 119
    TRAFFIC_SIGN_PROHIBITORY_SPEED_LIMIT_ZONE_5_END = 120
    TRAFFIC_SIGN_PROHIBITORY_SPEED_LIMIT_ZONE_5_BEGIN = 121
    TRAFFIC_SIGN_PROHIBITORY_SPEED_LIMIT_ZONE_10_BEGIN = 122
    TRAFFIC_SIGN_PROHIBITORY_SPEED_LIMIT_ZONE_10_END = 123
    TRAFFIC_SIGN_PROHIBITORY_SPEED_LIMIT_ZONE_15_END = 124
    TRAFFIC_SIGN_PROHIBITORY_SPEED_LIMIT_ZONE_15_BEGIN = 125
    TRAFFIC_SIGN_PROHIBITORY_SPEED_LIMIT_ZONE_20_BEGIN = 126
    TRAFFIC_SIGN_PROHIBITORY_SPEED_LIMIT_ZONE_20_END = 127
    TRAFFIC_SIGN_PROHIBITORY_SPEED_LIMIT_ZONE_25_END = 128
    TRAFFIC_SIGN_PROHIBITORY_SPEED_LIMIT_ZONE_25_BEGIN = 129
    TRAFFIC_SIGN_PROHIBITORY_SPEED_LIMIT_ZONE_30_END = 130
    TRAFFIC_SIGN_PROHIBITORY_SPEED_LIMIT_ZONE_30_BEGIN = 131
    TRAFFIC_SIGN_PROHIBITORY_SPEED_LIMIT_ZONE_35_END = 132
    TRAFFIC_SIGN_PROHIBITORY_SPEED_LIMIT_ZONE_35_BEGIN = 133
    TRAFFIC_SIGN_PROHIBITORY_SPEED_LIMIT_ZONE_40_END = 134
    TRAFFIC_SIGN_PROHIBITORY_SPEED_LIMIT_ZONE_40_BEGIN = 135
    TRAFFIC_SIGN_PROHIBITORY_SPEED_LIMIT_ZONE_45_BEGIN = 136
    TRAFFIC_SIGN_PROHIBITORY_SPEED_LIMIT_ZONE_45_END = 137
    TRAFFIC_SIGN_PROHIBITORY_SPEED_LIMIT_ZONE_50_BEGIN = 138
    TRAFFIC_SIGN_PROHIBITORY_SPEED_LIMIT_ZONE_50_END = 139
    TRAFFIC_SIGN_PROHIBITORY_SPEED_LIMIT_ZONE_55_END = 140
    TRAFFIC_SIGN_PROHIBITORY_SPEED_LIMIT_ZONE_55_BEGIN = 141
    TRAFFIC_SIGN_PROHIBITORY_SPEED_LIMIT_ZONE_60_END = 142
    TRAFFIC_SIGN_PROHIBITORY_SPEED_LIMIT_ZONE_60_BEGIN = 143
    TRAFFIC_SIGN_PROHIBITORY_SPEED_LIMIT_ZONE_65_END = 144
    TRAFFIC_SIGN_PROHIBITORY_SPEED_LIMIT_ZONE_65_BEGIN = 145
    TRAFFIC_SIGN_PROHIBITORY_SPEED_LIMIT_ZONE_70_END = 146
    TRAFFIC_SIGN_PROHIBITORY_SPEED_LIMIT_ZONE_70_BEGIN = 147
    TRAFFIC_SIGN_PROHIBITORY_SPEED_LIMIT_ZONE_75_END = 148
    TRAFFIC_SIGN_PROHIBITORY_SPEED_LIMIT_ZONE_75_BEGIN = 149
    TRAFFIC_SIGN_PROHIBITORY_SPEED_LIMIT_ZONE_80_BEGIN = 150
    TRAFFIC_SIGN_PROHIBITORY_SPEED_LIMIT_ZONE_80_END = 151
    TRAFFIC_SIGN_PROHIBITORY_SPEED_LIMIT_ZONE_85_END = 152
    TRAFFIC_SIGN_PROHIBITORY_SPEED_LIMIT_ZONE_85_BEGIN = 153
    TRAFFIC_SIGN_PROHIBITORY_SPEED_LIMIT_ZONE_90_BEGIN = 154
    TRAFFIC_SIGN_PROHIBITORY_SPEED_LIMIT_ZONE_90_END = 155
    TRAFFIC_SIGN_PROHIBITORY_SPEED_LIMIT_ZONE_95_BEGIN = 156
    TRAFFIC_SIGN_PROHIBITORY_SPEED_LIMIT_ZONE_95_END = 157
    TRAFFIC_SIGN_PROHIBITORY_SPEED_LIMIT_ZONE_100_END = 158
    TRAFFIC_SIGN_PROHIBITORY_SPEED_LIMIT_ZONE_100_BEGIN = 159
    TRAFFIC_SIGN_PROHIBITORY_SPEED_LIMIT_ZONE_105_END = 160
    TRAFFIC_SIGN_PROHIBITORY_SPEED_LIMIT_ZONE_105_BEGIN = 161
    TRAFFIC_SIGN_PROHIBITORY_SPEED_LIMIT_ZONE_110_END = 162
    TRAFFIC_SIGN_PROHIBITORY_SPEED_LIMIT_ZONE_110_BEGIN = 163
    TRAFFIC_SIGN_PROHIBITORY_SPEED_LIMIT_ZONE_115_BEGIN = 164
    TRAFFIC_SIGN_PROHIBITORY_SPEED_LIMIT_ZONE_115_END = 165
    TRAFFIC_SIGN_PROHIBITORY_SPEED_LIMIT_ZONE_120_BEGIN = 166
    TRAFFIC_SIGN_PROHIBITORY_SPEED_LIMIT_ZONE_120_END = 167
    TRAFFIC_SIGN_PROHIBITORY_SPEED_LIMIT_ZONE_125_BEGIN = 168
    TRAFFIC_SIGN_PROHIBITORY_SPEED_LIMIT_ZONE_125_END = 169
    TRAFFIC_SIGN_PROHIBITORY_SPEED_LIMIT_ZONE_130_END = 170
    TRAFFIC_SIGN_PROHIBITORY_SPEED_LIMIT_ZONE_130_BEGIN = 171
    TRAFFIC_SIGN_ROAD_TYPE_MOTORWAY_BEGIN = 172
    TRAFFIC_SIGN_ROAD_TYPE_MOTORWAY_END = 173
    TRAFFIC_SIGN_SPECIAL_VULNURABLE_ROAD_USER_CROSSING = 174
    TRAFFIC_SIGN_SPECIAL_VULNURABLE_ROAD_USER_PATH_WAY = 175
    TRAFFIC_SIGN_WARNING_ANIMAL = 176
    TRAFFIC_SIGN_WARNING_CHILDREN = 177
    TRAFFIC_SIGN_WARNING_CONGESTION_AHEAD = 178
    TRAFFIC_SIGN_WARNING_CROSSROADS = 179
    TRAFFIC_SIGN_WARNING_CROSSING = 180
    TRAFFIC_SIGN_WARNING_CURVE = 181
    TRAFFIC_SIGN_WARNING_CYCLISTS = 182
    TRAFFIC_SIGN_WARNING_DOUBLE_CURVE = 183
    TRAFFIC_SIGN_WARNING_GENERIC_WARNING = 184
    TRAFFIC_SIGN_WARNING_MERGING_TRAFFIC = 185
    TRAFFIC_SIGN_WARNING_ROAD_BUMP = 186
    TRAFFIC_SIGN_WARNING_ROAD_WORK_END = 187
    TRAFFIC_SIGN_WARNING_ROAD_WORK_BEGIN = 188
    TRAFFIC_SIGN_WARNING_ROAD_NARROWS = 189
    TRAFFIC_SIGN_WARNING_ROUGH_ROAD = 190
    TRAFFIC_SIGN_WARNING_ROUNDABOUT = 191
    TRAFFIC_SIGN_WARNING_SLIPPERY = 192
    TRAFFIC_SIGN_WARNING_TRAFFIC_SIGNAL_AHEAD = 193
    TRAFFIC_SIGN_WARNING_TUNNEL_AHEAD = 194
    TRAFFIC_SIGN_WARNING_TWO_WAY_TRAFFIC = 195

    def to_default(self) -> DefaultBoxDetectionLabel:
        """Inherited, see superclass."""
        if self.name.startswith("TRAFFIC_SIGN_"):
            return DefaultBoxDetectionLabel.TRAFFIC_SIGN
        mapping = {
            ZodBoxDetectionLabel.ANIMAL: DefaultBoxDetectionLabel.ANIMAL,
            ZodBoxDetectionLabel.DYNAMIC_BARRIER: DefaultBoxDetectionLabel.BARRIER,
            ZodBoxDetectionLabel.INCONCLUSIVE: DefaultBoxDetectionLabel.OTHER,
            ZodBoxDetectionLabel.PEDESTRIAN: DefaultBoxDetectionLabel.PERSON,
            ZodBoxDetectionLabel.POLE_OBJECT_INCONCLUSIVE: DefaultBoxDetectionLabel.GENERIC_OBJECT,
            ZodBoxDetectionLabel.POLE_OBJECT_LAMP_POLE: DefaultBoxDetectionLabel.GENERIC_OBJECT,
            ZodBoxDetectionLabel.POLE_OBJECT_LANDMARK_POLE: DefaultBoxDetectionLabel.GENERIC_OBJECT,
            ZodBoxDetectionLabel.POLE_OBJECT_LARGE_LANDMARK_POLE: DefaultBoxDetectionLabel.GENERIC_OBJECT,
            ZodBoxDetectionLabel.POLE_OBJECT_OTHER: DefaultBoxDetectionLabel.GENERIC_OBJECT,
            ZodBoxDetectionLabel.POLE_OBJECT_PILLAR: DefaultBoxDetectionLabel.GENERIC_OBJECT,
            ZodBoxDetectionLabel.POLE_OBJECT_UNCLEAR: DefaultBoxDetectionLabel.GENERIC_OBJECT,
            ZodBoxDetectionLabel.TRAFFIC_BEACON: DefaultBoxDetectionLabel.GENERIC_OBJECT,
            # NOTE: ZOD has no traffic cone class; its traffic guides are delineator posts, bollards, reflectors,
            # snow markers and attention markers (about 0.1 x 0.15 x 0.85 m), mapped to barriers as in AV2 (bollard).
            ZodBoxDetectionLabel.TRAFFIC_GUIDE_ATTENTION: DefaultBoxDetectionLabel.BARRIER,
            ZodBoxDetectionLabel.TRAFFIC_GUIDE_BOLLARD: DefaultBoxDetectionLabel.BARRIER,
            ZodBoxDetectionLabel.TRAFFIC_GUIDE_INCONCLUSIVE: DefaultBoxDetectionLabel.BARRIER,
            ZodBoxDetectionLabel.TRAFFIC_GUIDE_OTHER: DefaultBoxDetectionLabel.BARRIER,
            ZodBoxDetectionLabel.TRAFFIC_GUIDE_REFLECTOR: DefaultBoxDetectionLabel.BARRIER,
            ZodBoxDetectionLabel.TRAFFIC_GUIDE_SNOW_MARKER: DefaultBoxDetectionLabel.BARRIER,
            ZodBoxDetectionLabel.TRAFFIC_GUIDE_UNCLEAR: DefaultBoxDetectionLabel.BARRIER,
            ZodBoxDetectionLabel.TRAFFIC_SIGN: DefaultBoxDetectionLabel.TRAFFIC_SIGN,
            ZodBoxDetectionLabel.TRAFFIC_SIGNAL: DefaultBoxDetectionLabel.TRAFFIC_LIGHT,
            ZodBoxDetectionLabel.VEHICLE_BUS: DefaultBoxDetectionLabel.VEHICLE,
            ZodBoxDetectionLabel.VEHICLE_CAR: DefaultBoxDetectionLabel.VEHICLE,
            ZodBoxDetectionLabel.VEHICLE_HEAVY_EQUIP: DefaultBoxDetectionLabel.VEHICLE,
            ZodBoxDetectionLabel.VEHICLE_INCONCLUSIVE: DefaultBoxDetectionLabel.VEHICLE,
            ZodBoxDetectionLabel.VEHICLE_OTHER: DefaultBoxDetectionLabel.VEHICLE,
            ZodBoxDetectionLabel.VEHICLE_TRAILER: DefaultBoxDetectionLabel.VEHICLE,
            ZodBoxDetectionLabel.VEHICLE_TRAM_TRAIN: DefaultBoxDetectionLabel.TRAIN,
            ZodBoxDetectionLabel.VEHICLE_TRUCK: DefaultBoxDetectionLabel.VEHICLE,
            ZodBoxDetectionLabel.VEHICLE_UNCLEAR: DefaultBoxDetectionLabel.VEHICLE,
            ZodBoxDetectionLabel.VEHICLE_VAN: DefaultBoxDetectionLabel.VEHICLE,
            # NOTE: ZOD's bicycle and motorcycle boxes include the rider (property ``with_rider``).
            ZodBoxDetectionLabel.VULNERABLE_VEHICLE_BICYCLE: DefaultBoxDetectionLabel.TWO_WHEELER,
            ZodBoxDetectionLabel.VULNERABLE_VEHICLE_INCONCLUSIVE: DefaultBoxDetectionLabel.OTHER,
            ZodBoxDetectionLabel.VULNERABLE_VEHICLE_MOTORCYCLE: DefaultBoxDetectionLabel.TWO_WHEELER,
            ZodBoxDetectionLabel.VULNERABLE_VEHICLE_OTHER: DefaultBoxDetectionLabel.OTHER,
            ZodBoxDetectionLabel.VULNERABLE_VEHICLE_PERSONAL_TRANSPORTER: DefaultBoxDetectionLabel.OTHER,
            ZodBoxDetectionLabel.VULNERABLE_VEHICLE_STROLLER: DefaultBoxDetectionLabel.OTHER,
            ZodBoxDetectionLabel.VULNERABLE_VEHICLE_UNCLEAR: DefaultBoxDetectionLabel.OTHER,
            ZodBoxDetectionLabel.VULNERABLE_VEHICLE_WHEELCHAIR: DefaultBoxDetectionLabel.OTHER,
        }
        return mapping[self]


@register_box_detection_label
class TruckDriveBoxDetectionLabel(BoxDetectionLabel):
    """TruckDrive mapped detection categories.

    The raw TruckDrive ``class-id`` strings are first collapsed into these categories via
    ``LABEL_MAPPING`` / ``MAPPED_CATEGORIES`` in :mod:`py123d.parser.truckdrive.truckdrive_constants`.
    """

    BIKE = 0
    PASSENGER_CAR = 1
    PERSON = 2
    ROAD_OBSTRUCTION = 3
    SEMI_TRUCK_CAB = 4
    SEMI_TRUCK_TRAILER = 5
    VEHICLE = 6
    TRAFFIC_SIGN = 7
    EMERGENCY_VEHICLE = 8

    def to_default(self) -> DefaultBoxDetectionLabel:
        """Inherited, see superclass."""
        mapping = {
            TruckDriveBoxDetectionLabel.BIKE: DefaultBoxDetectionLabel.TWO_WHEELER,
            TruckDriveBoxDetectionLabel.PASSENGER_CAR: DefaultBoxDetectionLabel.VEHICLE,
            TruckDriveBoxDetectionLabel.PERSON: DefaultBoxDetectionLabel.PERSON,
            TruckDriveBoxDetectionLabel.ROAD_OBSTRUCTION: DefaultBoxDetectionLabel.BARRIER,
            TruckDriveBoxDetectionLabel.SEMI_TRUCK_CAB: DefaultBoxDetectionLabel.VEHICLE,
            TruckDriveBoxDetectionLabel.SEMI_TRUCK_TRAILER: DefaultBoxDetectionLabel.VEHICLE,
            TruckDriveBoxDetectionLabel.VEHICLE: DefaultBoxDetectionLabel.VEHICLE,
            TruckDriveBoxDetectionLabel.TRAFFIC_SIGN: DefaultBoxDetectionLabel.TRAFFIC_SIGN,
            TruckDriveBoxDetectionLabel.EMERGENCY_VEHICLE: DefaultBoxDetectionLabel.VEHICLE,
        }
        return mapping[self]


@register_box_detection_label
class KesaiBoxDetectionLabel(BoxDetectionLabel):
    """
    Semantic labels of the auto-labeled bounding boxes of KE:SAI recordings.

    The fine-grained classes of the auto-labeling pipeline (``kesai-labs/autolabeler``), at least as detailed as the
    nuScenes detection classes. A two-wheeler is one box for rider and vehicle, as in nuPlan and PhysicalAI-AV.
    """

    CAR = 0
    VAN = 1
    TRUCK = 2
    BUS = 3
    TRAILER = 4
    CONSTRUCTION_VEHICLE = 5
    EMERGENCY_VEHICLE = 6
    PEDESTRIAN = 7
    TRAFFIC_OFFICER = 8
    BICYCLE = 9
    MOTORCYCLE = 10
    SCOOTER = 11
    TRAFFIC_SIGN = 12
    BARRIER = 13
    TRAFFIC_CONE = 14
    GENERIC_OBJECT = 15
    TRAFFIC_LIGHT = 16
    TRAIN = 17
    ANIMAL = 18
    OTHER = 19
    POLE = 20
    BIN = 21
    BOLLARD = 22
    PARKED_TWO_WHEELER = 23

    def to_default(self) -> DefaultBoxDetectionLabel:
        """Inherited, see superclass."""
        mapping = {
            KesaiBoxDetectionLabel.CAR: DefaultBoxDetectionLabel.VEHICLE,
            KesaiBoxDetectionLabel.VAN: DefaultBoxDetectionLabel.VEHICLE,
            KesaiBoxDetectionLabel.TRUCK: DefaultBoxDetectionLabel.VEHICLE,
            KesaiBoxDetectionLabel.BUS: DefaultBoxDetectionLabel.VEHICLE,
            KesaiBoxDetectionLabel.TRAILER: DefaultBoxDetectionLabel.VEHICLE,
            KesaiBoxDetectionLabel.CONSTRUCTION_VEHICLE: DefaultBoxDetectionLabel.VEHICLE,
            KesaiBoxDetectionLabel.EMERGENCY_VEHICLE: DefaultBoxDetectionLabel.VEHICLE,
            KesaiBoxDetectionLabel.PEDESTRIAN: DefaultBoxDetectionLabel.PERSON,
            KesaiBoxDetectionLabel.TRAFFIC_OFFICER: DefaultBoxDetectionLabel.PERSON,
            KesaiBoxDetectionLabel.BICYCLE: DefaultBoxDetectionLabel.TWO_WHEELER,
            KesaiBoxDetectionLabel.MOTORCYCLE: DefaultBoxDetectionLabel.TWO_WHEELER,
            KesaiBoxDetectionLabel.SCOOTER: DefaultBoxDetectionLabel.TWO_WHEELER,
            KesaiBoxDetectionLabel.TRAFFIC_SIGN: DefaultBoxDetectionLabel.TRAFFIC_SIGN,
            KesaiBoxDetectionLabel.BARRIER: DefaultBoxDetectionLabel.BARRIER,
            KesaiBoxDetectionLabel.TRAFFIC_CONE: DefaultBoxDetectionLabel.TRAFFIC_CONE,
            KesaiBoxDetectionLabel.GENERIC_OBJECT: DefaultBoxDetectionLabel.GENERIC_OBJECT,
            KesaiBoxDetectionLabel.TRAFFIC_LIGHT: DefaultBoxDetectionLabel.TRAFFIC_LIGHT,
            KesaiBoxDetectionLabel.TRAIN: DefaultBoxDetectionLabel.TRAIN,
            KesaiBoxDetectionLabel.ANIMAL: DefaultBoxDetectionLabel.ANIMAL,
            KesaiBoxDetectionLabel.OTHER: DefaultBoxDetectionLabel.OTHER,
            KesaiBoxDetectionLabel.POLE: DefaultBoxDetectionLabel.GENERIC_OBJECT,
            KesaiBoxDetectionLabel.BIN: DefaultBoxDetectionLabel.GENERIC_OBJECT,
            KesaiBoxDetectionLabel.BOLLARD: DefaultBoxDetectionLabel.BARRIER,
            KesaiBoxDetectionLabel.PARKED_TWO_WHEELER: DefaultBoxDetectionLabel.TWO_WHEELER,
        }
        return mapping[self]
