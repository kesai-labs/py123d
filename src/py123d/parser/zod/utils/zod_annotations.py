"""The image annotations of a ZOD keyframe: the 2D boxes of the objects and traffic signs, a semantic label map of the
ego road and the lane markings, and the scene tags with the raw polygons and polylines (custom modality ``zod_scene``).
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import numpy.typing as npt

from py123d.datatypes import (
    BoxDetection2D,
    BoxDetections2D,
    BoxDetections2DMetadata,
    CustomModality,
    CustomModalityMetadata,
    Timestamp,
)
from py123d.parser.camera_segmentation_registry import ZodCameraSegmentationLabel
from py123d.parser.registry import ZodBoxDetectionLabel
from py123d.parser.zod.utils.zod_constants import (
    ZOD_BOX_DETECTION_LABELS,
    ZOD_BOX_DETECTIONS_2D_ORIGINS,
    ZOD_CAMERA_ID,
    ZOD_SCENE_MODALITY_ID,
)

# Polygon classes of ego_road.json and lane_markings.json -> label. Lane-marking objects without a class are road
# paintings (they carry the Contains* properties, devkit zod/anno/lane.py RoadPaintingAnnotation).
_EGO_ROAD_LABELS = {
    "EgoRoad_Road": ZodCameraSegmentationLabel.EGO_ROAD,
    "EgoRoad_Debris": ZodCameraSegmentationLabel.EGO_ROAD_DEBRIS,
}
_LANE_LABELS = {
    "lm_solid": ZodCameraSegmentationLabel.LANE_MARKING_SOLID,
    "lm_dashed": ZodCameraSegmentationLabel.LANE_MARKING_DASHED,
    "lm_botts_dot": ZodCameraSegmentationLabel.LANE_MARKING_BOTTS_DOT,
    "lm_attention": ZodCameraSegmentationLabel.LANE_MARKING_ATTENTION,
    "shaded_area": ZodCameraSegmentationLabel.SHADED_AREA,
    None: ZodCameraSegmentationLabel.ROAD_PAINTING,
}


def _polygon_rings(geometry: Dict[str, Any]) -> List[npt.NDArray[np.int32]]:
    """The rings of a GeoJSON Polygon or MultiPolygon in pixel coordinates (cv2 points)."""
    if geometry.get("type") == "Polygon":
        polygons = [geometry["coordinates"]]
    elif geometry.get("type") == "MultiPolygon":
        polygons = geometry["coordinates"]
    else:
        return []
    rings = []
    for polygon in polygons:
        for ring in polygon:
            points = np.asarray(ring, dtype=np.float64).reshape(-1, 2)
            if len(points) >= 3 and np.all(np.isfinite(points)):
                rings.append(np.round(points).astype(np.int32))
    return rings


def rasterize_zod_image_annotations(
    ego_road: Optional[List[Dict[str, Any]]],
    lane_markings: Optional[List[Dict[str, Any]]],
    width: int,
    height: int,
) -> Optional[npt.NDArray[np.uint8]]:
    """Draws the ego road and lane-marking polygons into an (height, width) label map of
    :class:`~py123d.parser.camera_segmentation_registry.ZodCameraSegmentationLabel` ids.

    Each polygon is filled with the even-odd rule over its rings (holes stay open). The ego road is drawn first, then
    the lane markings, shaded areas and road paintings on top. The road edges and barriers of ``ego_road.json`` are
    polylines and are not drawn (they are kept in the ``zod_scene`` custom modality).

    :return: The label map, or None if neither annotation exists.
    """
    if ego_road is None and lane_markings is None:
        return None
    label_map = np.zeros((height, width), dtype=np.uint8)
    for objects, labels in ((ego_road or [], _EGO_ROAD_LABELS), (lane_markings or [], _LANE_LABELS)):
        for zod_object in objects:
            object_class = zod_object["properties"].get("class")
            label = labels.get(object_class)
            if label is None:
                if labels is _EGO_ROAD_LABELS:
                    continue  # road edges and barriers
                label = ZodCameraSegmentationLabel.LANE_MARKING_OTHER
            rings = _polygon_rings(zod_object["geometry"])
            if len(rings) == 1:
                cv2.fillPoly(label_map, rings, int(label))
            elif len(rings) > 1:
                mask = np.zeros((height, width), dtype=np.uint8)
                for ring in rings:  # XOR of the rings: even-odd fill, holes stay open
                    ring_mask = np.zeros_like(mask)
                    cv2.fillPoly(ring_mask, [ring], 1)
                    mask ^= ring_mask
                label_map[mask.astype(bool)] = int(label)
    return label_map


def _box_2d(geometry: Dict[str, Any]) -> Optional[List[float]]:
    """[x1, y1, x2, y2] of the points of a geometry, in pixels (devkit ``Box2D.from_points``)."""
    points = np.asarray(geometry.get("coordinates", []), dtype=np.float64).reshape(-1, 2)
    if len(points) == 0 or not np.all(np.isfinite(points)):
        return None
    return [float(points[:, 0].min()), float(points[:, 1].min()), float(points[:, 0].max()), float(points[:, 1].max())]


def zod_traffic_sign_label(sign_class: str) -> ZodBoxDetectionLabel:
    """The label of a traffic sign class of ``traffic_signs.json``, e.g. ``Prohibitory_MaximumSpeedLimit30Begin`` ->
    ``TRAFFIC_SIGN_PROHIBITORY_MAXIMUM_SPEED_LIMIT_30_BEGIN``; a class not in the list is ``TRAFFIC_SIGN_NOT_LISTED``."""
    words = re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[a-zA-Z])(?=[0-9])", "_", sign_class)
    name = "TRAFFIC_SIGN_" + re.sub(r"_+", "_", words).upper()
    return ZodBoxDetectionLabel.__members__.get(name, ZodBoxDetectionLabel.TRAFFIC_SIGN_NOT_LISTED)


def zod_box_detections_2d(
    objects: Optional[List[Dict[str, Any]]],
    traffic_signs: Optional[List[Dict[str, Any]]],
    timestamp: Timestamp,
) -> Optional[BoxDetections2D]:
    """The 2D boxes of the keyframe image: every object of ``object_detection.json`` (also those without a 3D box)
    and every sign of ``traffic_signs.json``, with the annotation uuid as track token (a sign shares it with its
    object) and the annotation project as origin. None if neither project exists.
    """
    if objects is None and traffic_signs is None:
        return None
    box_detections = []
    for origin, project_annotations in enumerate((objects or [], traffic_signs or [])):
        for annotation in project_annotations:
            box = _box_2d(annotation["geometry"])
            if box is None:
                continue
            properties = annotation["properties"]
            if origin == 0:
                label_key = (properties["class"], properties.get("type"))
                label = ZOD_BOX_DETECTION_LABELS.get(label_key, ZodBoxDetectionLabel.INCONCLUSIVE)
            else:
                label = zod_traffic_sign_label(properties["class"])
            box_detections.append(
                BoxDetection2D(box=box, label=label, origin=origin, track_token=properties.get("annotation_uuid"))
            )
    return BoxDetections2D(
        box_detections=box_detections,
        timestamp=timestamp,
        metadata=BoxDetections2DMetadata(
            camera_id=ZOD_CAMERA_ID,
            box_detection_label_class=ZodBoxDetectionLabel,
            origin_names=ZOD_BOX_DETECTIONS_2D_ORIGINS,
        ),
    )


def zod_scene(
    metadata: Optional[Any],
    road_condition: Optional[Dict[str, Any]],
    ego_road: Optional[List[Dict[str, Any]]],
    lane_markings: Optional[List[Dict[str, Any]]],
    timestamp: Timestamp,
) -> Optional[CustomModality]:
    """The custom modality ``zod_scene`` at the keyframe, or None if there is nothing to hold.

    Its metadata holds the ``scene_tags``: ``metadata.json`` (e.g. ``country_code``, ``scraped_weather``,
    ``road_type``, ``time_of_day``, ``collection_car``) and ``road_condition.json`` (``wetness``, ``snow_coverage``).
    Its data holds the GeoJSON features of ``ego_road`` (ego-road polygons, road-edge and barrier polylines) and
    ``lane_markings`` (polygons with ``InstanceID`` and the other properties) as given, in pixels of the keyframe image;
    an absent annotation is None.
    """
    if isinstance(metadata, str):  # the metadata.json of the Drives holds the JSON as a string
        metadata = json.loads(metadata)
    scene_tags = {**(metadata or {}), **(road_condition or {})}
    if not scene_tags and ego_road is None and lane_markings is None:
        return None
    return CustomModality(
        data={"ego_road": ego_road, "lane_markings": lane_markings},
        metadata=CustomModalityMetadata(modality_id=ZOD_SCENE_MODALITY_ID, metadata={"scene_tags": scene_tags}),
        timestamp=timestamp,
    )
