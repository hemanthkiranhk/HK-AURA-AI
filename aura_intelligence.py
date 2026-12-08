
# ============================================================
# HK AURA AI — INTELLIGENCE AND QUERY UNDERSTANDING
# VERSION 4.0
# ONE VISION. ONE INTELLIGENCE.
# ============================================================

import re
import cv2
import numpy as np

from PIL import Image
from typing import Any, Dict, List

from object_detection import detect_objects


# ============================================================
# OBJECT VOCABULARY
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
    "bag": ["bag", "bags"],
    "suitcase": ["suitcase", "luggage"],
    "bottle": ["bottle", "water bottle"],
    "chair": ["chair", "seat"],
    "laptop": ["laptop", "computer"],
    "cell phone": ["phone", "mobile", "cell phone"],
    "sports ball": ["ball", "sports ball"],
    "train": ["train"],
    "traffic light": ["traffic light", "signal light"],
    "umbrella": ["umbrella"],
    "book": ["book"],
    "cup": ["cup", "mug"],
    "keyboard": ["keyboard"],
    "mouse": ["computer mouse"],
    "tv": ["television", "tv"],
    "bowl": ["bowl"],
    "clock": ["clock"],
    "helmet": ["helmet"],
    "tie": ["tie", "neck tie"],
    "sunglasses": [
        "sunglasses", "sun glasses", "cooling glass",
        "cooling glasses", "dark glasses"
    ],
    "scissors": ["scissors"],
    "remote": ["remote control"],
    "banana": ["banana"],
    "apple": ["apple"],
    "sandwich": ["sandwich"],
    "pizza": ["pizza"]
}


# ============================================================
# ATTRIBUTES
# ============================================================

AURA_ATTRIBUTES = [
    "red", "blue", "green", "black", "white",
    "yellow", "orange", "pink", "purple", "brown",
    "gray", "grey", "dark", "light",
    "small", "large", "big", "long", "short",
    "bright", "striped", "spotted", "printed",
    "transparent"
]


# ============================================================
# ACTIONS
# ============================================================

AURA_ACTIVITY_TERMS = [
    "standing", "stand", "walking", "walk",
    "running", "run", "sitting", "sit",
    "carrying", "carry", "holding", "hold",
    "riding", "ride", "entering", "enter",
    "leaving", "leave", "opening", "open",
    "closing", "close", "looking", "look",
    "talking", "talk", "using", "use",
    "wearing", "wear", "reaching", "bend",
    "bending", "jumping", "jump", "waiting",
    "wait", "crossing", "cross", "following",
    "follow"
]


# ============================================================
# RELATIONSHIPS
# ============================================================

AURA_RELATION_TERMS = [
    "next to", "in front of", "in front",
    "behind", "beside", "between",
    "near", "inside", "outside",
    "under", "above", "with",
    "holding", "carrying", "following"
]


# ============================================================
# QUERY NORMALIZATION
# ============================================================

def normalize_query(query: str) -> str:

    query = str(query).lower().strip()

    query = re.sub(r"[^a-z0-9\s-]", " ", query)

    query = re.sub(r"\s+", " ", query)

    return query


def contains_phrase(text: str, phrase: str) -> bool:

    pattern = r"(?<!\w)" + re.escape(phrase) + r"(?!\w)"

    return bool(re.search(pattern, text))


# ============================================================
# NATURAL LANGUAGE UNDERSTANDING
# ============================================================

def understand_search_request(query: str) -> Dict[str, Any]:

    normalized = normalize_query(query)

    requested_objects = []
    requested_activities = []
    requested_attributes = []
    requested_relations = []

    # Objects
    for object_name, synonyms in AURA_OBJECT_TERMS.items():

        for synonym in synonyms:

            if contains_phrase(normalized, synonym):

                if object_name not in requested_objects:
                    requested_objects.append(object_name)

                break

    # Activities
    for activity in AURA_ACTIVITY_TERMS:

        if contains_phrase(normalized, activity):

            if activity not in requested_activities:
                requested_activities.append(activity)

    # Attributes
    for attribute in AURA_ATTRIBUTES:

        if contains_phrase(normalized, attribute):

            requested_attributes.append(attribute)

    # Relationships
    for relation in AURA_RELATION_TERMS:

        if contains_phrase(normalized, relation):

            requested_relations.append(relation)

    # Remove duplicate activity variants.
    if "stand" in requested_activities and "standing" in requested_activities:
        requested_activities.remove("stand")

    if "walk" in requested_activities and "walking" in requested_activities:
        requested_activities.remove("walk")

    if "run" in requested_activities and "running" in requested_activities:
        requested_activities.remove("run")

    if "carry" in requested_activities and "carrying" in requested_activities:
        requested_activities.remove("carry")

    if "hold" in requested_activities and "holding" in requested_activities:
        requested_activities.remove("hold")

    if "wear" in requested_activities and "wearing" in requested_activities:
        requested_activities.remove("wear")

    return {
        "normalized_query": normalized,
        "requested_objects": requested_objects,
        "requested_activities": requested_activities,
        "requested_attributes": requested_attributes,
        "requested_relations": requested_relations,

        "requires_visual_understanding": True,
        "requires_object_detection": bool(requested_objects),

        "requires_pose_analysis": any(
            activity in requested_activities
            for activity in [
                "standing", "walking", "running", "sitting"
            ]
        ),

        "requires_relationship_analysis": bool(
            requested_relations
        ),

        "requires_attribute_analysis": bool(
            requested_attributes
        )
    }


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

        normalized_objects = []

        for item in detections:

            if not isinstance(item, dict):
                continue

            label = item.get(
                "object",
                item.get("label", item.get("name", ""))
            )

            normalized_objects.append({
                "label": str(label).lower(),
                "confidence": float(
                    item.get("confidence", 0.0)
                ),
                "box": item.get("box")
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

    if not isinstance(analysis, dict) or not analysis.get("success"):

        return {
            "verified": False,
            "detected_objects": [],
            "missing_objects": requested_objects,
            "reason": "Object analysis unavailable"
        }

    detected = {
        item["label"]
        for item in analysis.get("objects", [])
    }

    aliases = {
        "people": {"person"},
        "human": {"person"},
        "bag": {"handbag", "backpack", "suitcase"},
        "vehicle": {"car", "bus", "truck", "motorcycle", "bicycle"}
    }

    missing = []

    for requested in requested_objects:

        accepted = aliases.get(
            requested.lower(),
            {requested.lower()}
        )

        if not detected.intersection(accepted):
            missing.append(requested)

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
            "landscape" if width > height
            else "portrait" if height > width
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
# FRAME ANALYSIS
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
        "attributes_verified": False,
        "relationships_verified": False,

        "verification_note": (
            "Query parsing identifies requested conditions. "
            "Dedicated visual and temporal models are still "
            "needed to verify actions, clothing attributes "
            "and object relationships."
        )
            }
    
