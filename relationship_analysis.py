
# ============================================================
# HK HYPERTECH — AURA AI
# ADVANCED SPATIAL RELATIONSHIP ANALYSIS ENGINE
# VERSION 2.0
# ============================================================

from __future__ import annotations

import math
import logging

from typing import Any, Dict, List, Optional, Tuple


ENGINE_NAME = "AURA Spatial Relationship Analysis"
ENGINE_VERSION = "2.0"

DEFAULT_PERSON_LABEL = "person"

DEFAULT_PROXIMITY_THRESHOLD = 0.35

LOGGER = logging.getLogger("AURA.RelationshipAnalysis")


# ============================================================
# LABEL NORMALIZATION
# ============================================================

def normalize_label(value: Any) -> str:
    """Normalize detection labels safely."""

    if value is None:
        return "unknown"

    return str(value).strip().lower() or "unknown"


def get_detection_label(
    detection: Dict[str, Any]
) -> str:

    return normalize_label(
        detection.get(
            "label",
            detection.get("object", "unknown")
        )
    )


# ============================================================
# BOUNDING BOX VALIDATION
# ============================================================

def normalize_box(
    box: Any
) -> Optional[Tuple[float, float, float, float]]:
    """
    Validate and normalize an XYXY bounding box.

    Returns:
        (x1, y1, x2, y2)
    """

    if box is None:
        return None

    try:

        if len(box) != 4:
            return None

        x1, y1, x2, y2 = map(float, box)

        values = (x1, y1, x2, y2)

        if not all(math.isfinite(v) for v in values):
            return None

        if x2 <= x1 or y2 <= y1:
            return None

        return x1, y1, x2, y2

    except (TypeError, ValueError, OverflowError):
        return None


# ============================================================
# GEOMETRY ENGINE
# ============================================================

def box_center(box: Any) -> Tuple[float, float]:
    """Calculate bounding-box center."""

    normalized = normalize_box(box)

    if normalized is None:
        raise ValueError("Invalid bounding box.")

    x1, y1, x2, y2 = normalized

    return (
        (x1 + x2) / 2.0,
        (y1 + y2) / 2.0
    )


def box_area(box: Any) -> float:
    """Calculate bounding-box area."""

    normalized = normalize_box(box)

    if normalized is None:
        return 0.0

    x1, y1, x2, y2 = normalized

    return (x2 - x1) * (y2 - y1)


def box_width(box: Any) -> float:

    normalized = normalize_box(box)

    if normalized is None:
        return 0.0

    return normalized[2] - normalized[0]


def box_height(box: Any) -> float:

    normalized = normalize_box(box)

    if normalized is None:
        return 0.0

    return normalized[3] - normalized[1]


def box_distance(
    box_a: Any,
    box_b: Any
) -> float:
    """Calculate Euclidean distance between box centers."""

    ax, ay = box_center(box_a)
    bx, by = box_center(box_b)

    return math.hypot(
        ax - bx,
        ay - by
    )


# ============================================================
# INTERSECTION AND OVERLAP ANALYSIS
# ============================================================

def intersection_area(
    box_a: Any,
    box_b: Any
) -> float:
    """Calculate intersection area of two bounding boxes."""

    a = normalize_box(box_a)
    b = normalize_box(box_b)

    if a is None or b is None:
        return 0.0

    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    width = max(
        0.0,
        min(ax2, bx2) - max(ax1, bx1)
    )

    height = max(
        0.0,
        min(ay2, by2) - max(ay1, by1)
    )

    return width * height


def calculate_iou(
    box_a: Any,
    box_b: Any
) -> float:
    """Calculate Intersection over Union."""

    intersection = intersection_area(
        box_a,
        box_b
    )

    union = (
        box_area(box_a)
        + box_area(box_b)
        - intersection
    )

    if union <= 0:
        return 0.0

    return intersection / union


def calculate_overlap_ratio(
    box_a: Any,
    box_b: Any
) -> float:
    """
    Calculate intersection relative to the smaller box.

    Useful for identifying substantial spatial overlap.
    """

    intersection = intersection_area(
        box_a,
        box_b
    )

    smaller_area = min(
        box_area(box_a),
        box_area(box_b)
    )

    if smaller_area <= 0:
        return 0.0

    return intersection / smaller_area


# ============================================================
# SPATIAL RELATIONSHIP ANALYSIS
# ============================================================

def analyze_spatial_relationship(
    person_box: Any,
    object_box: Any,
    proximity_threshold: float = DEFAULT_PROXIMITY_THRESHOLD
) -> Dict[str, Any]:
    """
    Analyze spatial geometry between a person detection
    and another object detection.

    This function does not establish physical interaction.
    """

    person = normalize_box(person_box)
    obj = normalize_box(object_box)

    if person is None or obj is None:

        return {
            "valid": False,
            "spatially_associated": False,
            "relationship_type": "spatial proximity only",
            "spatial_relation": "unknown",
            "reason": "Invalid bounding box"
        }

    proximity_threshold = float(
        proximity_threshold
    )

    if (
        not math.isfinite(proximity_threshold)
        or proximity_threshold < 0
    ):
        raise ValueError(
            "Proximity threshold must be finite and non-negative."
        )

    px1, py1, px2, py2 = person
    ox1, oy1, ox2, oy2 = obj

    person_center = box_center(person)
    object_center = box_center(obj)

    distance = math.hypot(
        person_center[0] - object_center[0],
        person_center[1] - object_center[1]
    )

    person_diagonal = math.hypot(
        px2 - px1,
        py2 - py1
    )

    relative_distance = distance / max(
        person_diagonal,
        1.0
    )

    object_center_inside_person = (
        px1 <= object_center[0] <= px2
        and py1 <= object_center[1] <= py2
    )

    person_center_inside_object = (
        ox1 <= person_center[0] <= ox2
        and oy1 <= person_center[1] <= oy2
    )

    intersection = intersection_area(
        person,
        obj
    )

    iou = calculate_iou(
        person,
        obj
    )

    overlap_ratio = calculate_overlap_ratio(
        person,
        obj
    )

    boxes_overlap = intersection > 0

    nearby = (
        relative_distance <= proximity_threshold
    )

    associated = (
        boxes_overlap or nearby
    )

    if object_center_inside_person:

        spatial_relation = "object_center_inside_person_box"

    elif person_center_inside_object:

        spatial_relation = "person_center_inside_object_box"

    elif boxes_overlap:

        spatial_relation = "bounding_boxes_overlap"

    elif nearby:

        spatial_relation = "nearby"

    else:

        spatial_relation = "spatially_separate"

    return {

        "valid": True,

        "spatially_associated": bool(associated),

        "relationship_type": "spatial proximity only",

        "spatial_relation": spatial_relation,

        "center_distance": round(distance, 3),

        "relative_distance": round(
            relative_distance,
            4
        ),

        "intersection_area": round(
            intersection,
            3
        ),

        "iou": round(iou, 4),

        "overlap_ratio": round(
            overlap_ratio,
            4
        ),

        "boxes_overlap": bool(boxes_overlap),

        "object_center_inside_person": bool(
            object_center_inside_person
        ),

        "person_center_inside_object": bool(
            person_center_inside_object
        ),

        "proximity_threshold": proximity_threshold,

        "reason": (
            "Spatial overlap or proximity observed."
            if associated
            else "No significant spatial association observed."
        )

    }


# ============================================================
# DETECTION VALIDATION
# ============================================================

def validate_detections(
    detections: Any
) -> List[Dict[str, Any]]:
    """Filter malformed detection records."""

    if not isinstance(detections, (list, tuple)):
        return []

    valid_detections = []

    for detection in detections:

        if not isinstance(detection, dict):
            continue

        box = normalize_box(
            detection.get("box")
        )

        if box is None:
            continue

        item = dict(detection)

        item["box"] = list(box)

        item["_normalized_label"] = get_detection_label(
            detection
        )

        valid_detections.append(item)

    return valid_detections


# ============================================================
# MAIN RELATIONSHIP ENGINE
# ============================================================

def analyze_relationships(
    detections: List[Dict[str, Any]],
    person_label: str = DEFAULT_PERSON_LABEL,
    proximity_threshold: float = DEFAULT_PROXIMITY_THRESHOLD
) -> List[Dict[str, Any]]:
    """
    Analyze spatial associations between person detections
    and other detected objects.

    Backward-compatible interface:

        analyze_relationships(detections)

    Results describe bounding-box geometry only.

    They do not prove holding, carrying, touching,
    ownership, identity or physical interaction.
    """

    person_label = normalize_label(
        person_label
    )

    valid_detections = validate_detections(
        detections
    )

    people = [
        item for item in valid_detections
        if item["_normalized_label"] == person_label
    ]

    objects = [
        item for item in valid_detections
        if item["_normalized_label"] != person_label
    ]

    relationships = []

    for person_index, person in enumerate(people):

        person_box = person["box"]

        for object_index, obj in enumerate(objects):

            obj_box = obj["box"]

            spatial = analyze_spatial_relationship(
                person_box,
                obj_box,
                proximity_threshold=proximity_threshold
            )

            if not spatial.get("valid"):
                continue

            person_confidence = person.get(
                "confidence"
            )

            object_confidence = obj.get(
                "confidence"
            )

            relationships.append({

                "person_object": person_label,

                "object": obj["_normalized_label"],

                "person_index": person_index,

                "object_index": object_index,

                "person_box": list(person_box),

                "object_box": list(obj_box),

                "person_confidence": person_confidence,

                "object_confidence": object_confidence,

                **spatial

            })

    return relationships


# ============================================================
# ENGINE DIAGNOSTICS
# ============================================================

def relationship_engine_status() -> Dict[str, Any]:

    return {

        "success": True,

        "engine": ENGINE_NAME,

        "version": ENGINE_VERSION,

        "capabilities": [

            "Bounding-box validation",

            "Person-object spatial association",

            "Center-distance calculation",

            "Normalized relative distance",

            "Intersection over Union",

            "Bounding-box overlap analysis",

            "Containment analysis",

            "Spatial proximity classification"

        ],

        "limitations": [

            "Does not prove physical interaction",

            "Does not recognize holding or carrying",

            "Does not establish object ownership",

            "Does not identify people",

            "Does not perform temporal action recognition"

        ]

    }


# ============================================================
# END OF AURA SPATIAL RELATIONSHIP ENGINE V2.0
# ============================================================
