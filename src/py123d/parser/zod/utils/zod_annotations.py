"""The image-space annotation projects of ZOD: a semantic label map of the ego road and the lane markings, and a
record of the annotations that 123D has no modality for (2D boxes, traffic signs, road condition, polylines)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import numpy.typing as npt

from py123d.parser.camera_segmentation_registry import ZodCameraSegmentationLabel
from py123d.parser.zod.utils.zod_utils import read_json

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
    polylines and are not drawn (they are kept in the annotation record).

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
    """[xmin, ymin, xmax, ymax] of a MultiPoint geometry (devkit Box2D.from_points)."""
    points = np.asarray(geometry.get("coordinates", []), dtype=np.float64).reshape(-1, 2)
    if len(points) == 0:
        return None
    return [float(points[:, 0].min()), float(points[:, 1].min()), float(points[:, 0].max()), float(points[:, 1].max())]


def _read_optional(root: Path, relative_path: Optional[str]) -> Optional[Any]:
    if relative_path is None or not (root / relative_path).exists():
        return None
    return read_json(root / relative_path)


def zod_annotation_record(
    root: Path,
    annotation_paths: Dict[str, str],
    metadata_path: Optional[str],
) -> Dict[str, Any]:
    """The annotations of a keyframe that 123D has no modality for, as plain Python data.

    - ``objects_2d``: the 2D box (pixels of the keyframe image, [xmin, ymin, xmax, ymax]) of every object of
      ``object_detection.json`` with its uuid, class, type, ``unclear``, ``occlusion_ratio`` and whether it has a 3D box.
    - ``traffic_signs``: the 2D boxes of ``traffic_signs.json`` with the traffic-sign class (156 classes) and properties.
    - ``ego_road`` and ``lane_markings``: the polygons and polylines (pixels) with their properties.
    - ``road_condition``: ``{"wetness": bool, "snow_coverage": bool}``.
    - ``metadata``: ``metadata.json`` (country, weather, road type, time of day, collection car, ...).

    Absent annotation files give None.
    """
    record: Dict[str, Any] = {}
    objects = _read_optional(root, annotation_paths.get("object_detection"))
    record["objects_2d"] = (
        [
            {
                "uuid": zod_object["properties"].get("annotation_uuid"),
                "class": zod_object["properties"].get("class"),
                "type": zod_object["properties"].get("type"),
                "unclear": bool(zod_object["properties"].get("unclear", False)),
                "occlusion_ratio": zod_object["properties"].get("occlusion_ratio"),
                "has_3d": "location_3d" in zod_object["properties"],
                "box_2d": _box_2d(zod_object["geometry"]),
            }
            for zod_object in objects
        ]
        if objects is not None
        else None
    )
    signs = _read_optional(root, annotation_paths.get("traffic_signs"))
    record["traffic_signs"] = (
        [{"box_2d": _box_2d(sign["geometry"]), "properties": sign["properties"]} for sign in signs]
        if signs is not None
        else None
    )
    for project in ("ego_road", "lane_markings"):
        objects = _read_optional(root, annotation_paths.get(project))
        record[project] = (
            [{"geometry": zod_object["geometry"], "properties": zod_object["properties"]} for zod_object in objects]
            if objects is not None
            else None
        )
    record["road_condition"] = _read_optional(root, annotation_paths.get("road_condition"))
    record["metadata"] = _read_optional(root, metadata_path)
    return record
