
# ============================================================
# HK AURA AI — INTELLIGENCE AND QUERY UNDERSTANDING
# VERSION 3.0
# ============================================================

import re
import cv2
import numpy as np

from PIL import Image
from typing import Any, Dict, List

from object_detection import detect_objects


# ============================================================
# OBJECT VOCABULARY
# Maps natural-language terms to detectable object classes.
# ============================================================

AURA_OBJECT_TERMS = {
    "person": [
        "person", "people", "human", "man", "woman",
        "girl", "girls", "boy", "boys", "someone",
        "somebody", "individual", "pedestrian"
    ],
    "car": ["car", "cars", "vehicle", "automobile"],
    "bus": ["bus", "buses"],
    "truck": ["truck", "lorry"],
    "bicycle": ["bicycle", "bike", "cycle"],
    "motorcycle": ["motorcycle", "motorbike"],
    "dog": ["dog", "puppy"],
    "cat": ["cat", "kitten"],
    "backpack": ["backpack", "rucksack"],
    "handbag": ["handbag", "purse"],
    "suitcase": ["suitcase", "luggage"],
    "bottle": ["bottle", "water bottle"],
    "chair": ["chair", "seat"],
    "laptop": ["laptop", "computer"],
    "cell phone": ["phone", "mobile", "cell phone"],
    "sports ball": ["ball", "sports ball"],
    "train": ["train"],
    "traffic light": ["traffic light"],
    "umbrella": ["umbrella"],
    "book": ["book"],
    "cup": ["cup", "mug"],
    "keyboard": ["keyboard"],
    "mouse": ["computer mouse"],
    "tv": ["television", "tv"],
    "bowl": ["bowl"],
    "clock": ["clock", "watch"],
    "helmet": ["helmet"],
    "tie": ["tie", "neck tie"],
    "sunglasses": ["sunglasses"],
    "scissors": ["scissors"],
    "remote": ["remote control"],
    "banana": ["banana"],
    "apple": ["apple"],
    "sandwich": ["sandwich"],
    "pizza": ["pizza"],
    "bicycle": ["bicycle", "bike", "cycle"]
}


# ============================================================
# ATTRIBUTES
# ============================================================

AURA_ATTRIBUTES = [
    "red", "blue", "green", "black", "white",
    "yellow", "orange", "pink", "purple", "brown",
    "gray", "grey", "dark", "light",
    "small", "large", "big", "long", "short",
    "bright", "dark-colored", "striped",
    "spotted", "printed", "transparent"
]


# ============================================================
# ACTIVITIES AND ACTION WORDS
# These are query hints, not proof of an action.
# ============================================================

AURA_ACTIVITY_TERMS = [
    "standing", "walking", "running", "sitting",
    "carrying", "holding", "riding", "entering",
    "leaving", "opening", "closing", "looking",
    "talking", "using", "wearing", "reaching",
    "bending", "jumping", "waiting", "crossing"
]


# ============================================================
# RELATIONSHIPS
# ============================================================

AURA_RELATION_TERMS = [
    "near", "next to", "beside", "behind",
    "in front of", "inside", "outside",
    "under", "above", "between", "on",
    "in", "with", "holding", "carrying"
]


# ============================================================
# IMAGE PREPARATION
# ============================================================

def prepare_image(image: Any):

    if image is None:
        return None

    try:

        if isinstance(image, Image.Image):
            return image.convert("RGB")

        if isinstance(image, np.ndarray):

            if image.size == 0:
                return None

            if image.ndim == 2:
                return cv2.cvtColor(
                    image,
                    cv2.COLOR_GRAY2BGR
                )

            if image.ndim == 3 and image.shape[2] == 4:
                image = cv2.cvtColor(
                    image,
                    cv2.COLOR_BGRA2BGR
                )

            if image.ndim != 3 or image.shape[2] != 3:
                return None

            return np.ascontiguousarray(image)

    except Exception:
        return None

    return None


# ============================================================
# QUERY NORMALIZATION
# ============================================================

def normalize_query(query: str) -> str:

    query = str(query).lower().strip()

    query = re.sub(r"[^a-z0-9\s-]", " ", query)

    query = re.sub(r"\s+", " ", query)

    return query


# ============================================================
# QUERY UNDERSTANDING
# ============================================================

def understand_search_request(query: str) -> Dict[str, Any]:

    normalized = normalize_query(query)

    words = set(normalized.split())

    requested_objects = []

    requested_activities = []

    requested_attributes = []

    requested_relations = []

    # Find object synonyms.
    for object_name, synonyms in AURA_OBJECT_TERMS.items():

        for synonym in synonyms:

            if " " in synonym:

                if synonym in normalized:
                    if object_name not in requested_objects:
                        requested_objects.append(object_name)

                    break

            elif synonym in words:

                if object_name not in requested_objects:
                    requested_objects.append(object_name)

                break

    # Find activities.
    for activity in AURA_ACTIVITY_TERMS:

        if activity in normalized:
            requested_activities.append(activity)

    # Find visual attributes.
    for attribute in AURA_ATTRIBUTES:

        if attribute in words:
            requested_attributes.append(attribute)

    # Find spatial relationships.
    for relation in AURA_RELATION_TERMS:

        if relation in normalized:
            requested_relations.append(relation)

    return {
        "normalized_query": normalized,
        "requested_objects": requested_objects,
        "requested_activities": requested_activities,
        "requested_attributes": requested_attributes,
        "requested_relations": requested_relations,
        "requires_visual_understanding": True
    }


# ============================================================
# OBJECT DETECTION
# ============================================================

def analyze_objects(
    image: Any,
    confidence: float = 0.30
) -> Dict[str, Any]:

    prepared = prepare_image(image)

    if prepared is None:

        return {
            "success": False,
            "objects": [],
            "error": "Invalid image"
        }

    if isinstance(prepared, Image.Image):

        prepared = cv2.cvtColor(
            np.array(prepared),
            cv2.COLOR_RGB2BGR
        )

    try:

        detections = detect_objects(
            prepared,
            confidence=confidence
        )

        if isinstance(detections, dict):

            objects = detections.get(
                "objects",
                detections.get("detections", [])
            )

        elif isinstance(detections, list):

            objects = detections

        else:

            objects = []

        normalized_objects = []

        for item in objects:

            if not isinstance(item, dict):
                continue

            label = item.get(
    "label",
    item.get(
        "object",
        item.get(
            "class_name",
            item.get("name", "")
        )
    )
            )

            normalized_objects.append({
                "label": str(label).lower(),
                "confidence": float(
                    item.get(
                        "confidence",
                        item.get("score", 0.0)
                    )
                ),
                "box": item.get(
                    "box",
                    item.get("bbox")
                )
            })

        return {
            "success": True,
            "objects": normalized_objects,
            "error": None
        }

    except Exception as error:

        return {
            "success": False,
            "objects": [],
            "error": str(error)
        }


# ============================================================
# OBJECT EVIDENCE
# ============================================================

def evaluate_object_evidence(
    analysis: Dict[str, Any],
    requested_objects: List[str]
) -> Dict[str, Any]:

    if not isinstance(analysis, dict):

        return {
            "verified": False,
            "detected_objects": [],
            "missing_objects": requested_objects,
            "reason": "Invalid analysis"
        }

    if not analysis.get("success"):

        return {
            "verified": False,
            "detected_objects": [],
            "missing_objects": requested_objects,
            "reason": analysis.get(
                "error",
                "Object detection failed"
            )
        }

    detected = {
        item["label"]
        for item in analysis.get("objects", [])
        if isinstance(item, dict)
    }

    missing = [
        requested
        for requested in requested_objects
        if requested.lower() not in detected
    ]

    return {
        "verified": len(missing) == 0,
        "detected_objects": sorted(detected),
        "missing_objects": missing,
        "reason": (
            "Requested object classes detected"
            if not missing
            else "Some requested object classes were not detected"
        )
    }


# ============================================================
# IMAGE DESCRIPTION DATA
# ============================================================

def describe_visual_content(image: Any) -> Dict[str, Any]:

    prepared = prepare_image(image)

    if prepared is None:

        return {
            "success": False,
            "description": "Image unavailable"
        }

    if isinstance(prepared, Image.Image):
        width, height = prepared.size

    else:
        height, width = prepared.shape[:2]

    return {
        "success": True,
        "width": int(width),
        "height": int(height),
        "orientation": (
            "landscape"
            if width > height
            else "portrait"
            if height > width
            else "square"
        ),
        "aspect_ratio": round(
            width / max(height, 1),
            3
        )
    }


# ============================================================
# COMPLETE IMAGE ANALYSIS
# ============================================================

def analyze_image(image: Any) -> Dict[str, Any]:

    object_data = analyze_objects(image)

    visual_data = describe_visual_content(image)

    return {
        "success": object_data["success"],
        "objects": object_data["objects"],
        "visual": visual_data,
        "error": object_data.get("error")
    }


# ============================================================
# FRAME ANALYSIS FOR A QUERY
# ============================================================

def analyze_frame_for_query(
    image: Any,
    query: str
) -> Dict[str, Any]:

    request = understand_search_request(query)

    analysis = analyze_image(image)

    evidence = evaluate_object_evidence(
        analysis,
        request["requested_objects"]
    )

    return {
        "query": request,
        "analysis": analysis,
        "object_evidence": evidence,
        "activities_verified": False,
        "activity_note": (
            "Activities require a dedicated action-recognition "
            "or temporal video model."
        )
    }
    
