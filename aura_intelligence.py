
# ============================================================
# HK AURA AI — UNIFIED VISUAL INTELLIGENCE
# VERSION 2.1
# ONE VISION. ONE INTELLIGENCE.
# ============================================================

import re
import cv2
import numpy as np

from PIL import Image
from typing import Dict, Any

from object_detection import detect_objects


# ============================================================
# CONFIGURATION
# ============================================================

AURA_VERSION = "2.1"

DEFAULT_CONFIDENCE = 0.30


# ============================================================
# PART 1 — IMAGE CONVERSION
# ============================================================

def prepare_image(image):

    if image is None:
        return None

    if isinstance(image, Image.Image):
        return image.convert("RGB")

    if not isinstance(image, np.ndarray):
        return None

    if image.size == 0:
        return None

    try:

        if image.ndim == 2:
            return Image.fromarray(image).convert("RGB")

        if image.ndim == 3 and image.shape[2] == 3:

            rgb = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2RGB
            )

            return Image.fromarray(rgb)

        if image.ndim == 3 and image.shape[2] == 4:

            rgb = cv2.cvtColor(
                image,
                cv2.COLOR_BGRA2RGB
            )

            return Image.fromarray(rgb)

    except Exception:
        return None

    return None


# ============================================================
# PART 2 — OBJECT ANALYSIS
# ============================================================

def analyze_objects(
    image,
    confidence=DEFAULT_CONFIDENCE
):

    prepared = prepare_image(image)

    if prepared is None:

        return {
            "success": False,
            "objects": [],
            "error": "Invalid image"
        }

    rgb = np.asarray(prepared)

    bgr = cv2.cvtColor(
        rgb,
        cv2.COLOR_RGB2BGR
    )

    try:

        detections = detect_objects(
            bgr,
            confidence=confidence
        )

        objects = []

        for item in detections:

            box = item.get("box", [])

            if len(box) != 4:
                continue

            objects.append({

                "label": str(
                    item.get("object", "unknown")
                ),

                "confidence": round(
                    float(item.get("confidence", 0)),
                    4
                ),

                "bounding_box": [
                    float(value)
                    for value in box
                ]

            })

        return {

            "success": True,

            "objects": objects,

            "object_count": len(objects),

            "image_width": prepared.width,

            "image_height": prepared.height

        }

    except Exception as error:

        return {

            "success": False,

            "objects": [],

            "error": str(error)

        }


# ============================================================
# PART 3 — VISUAL INFORMATION
# ============================================================

def describe_visual_content(image):

    prepared = prepare_image(image)

    if prepared is None:

        return {
            "success": False,
            "description": "Image unavailable"
        }

    width, height = prepared.size

    aspect_ratio = round(
        width / max(height, 1),
        3
    )

    if width > height:
        orientation = "Landscape"

    elif height > width:
        orientation = "Portrait"

    else:
        orientation = "Square"

    return {

        "success": True,

        "width": width,

        "height": height,

        "orientation": orientation,

        "aspect_ratio": aspect_ratio,

        "colour_mode": prepared.mode

    }


# ============================================================
# PART 4 — UNIFIED IMAGE ANALYSIS
# ============================================================

def analyze_image(image):

    object_results = analyze_objects(image)

    visual_results = describe_visual_content(image)

    if not visual_results.get("success"):

        return {

            "success": False,

            "error": "Image analysis failed"

        }

    if not object_results.get("success"):

        return {

            "success": False,

            "error": object_results.get(
                "error",
                "Object analysis failed"
            )

        }

    return {

        "success": True,

        "aura_version": AURA_VERSION,

        "visual_information": visual_results,

        "object_analysis": object_results,

        "analysis_type": "Visual object analysis"

    }


# ============================================================
# PART 5 — NATURAL LANGUAGE QUERY UNDERSTANDING
# ============================================================

AURA_OBJECT_TERMS = {

    "person": [
        "person",
        "people",
        "human",
        "man",
        "woman"
    ],

    "car": [
        "car",
        "vehicle",
        "automobile"
    ],

    "bus": ["bus"],

    "truck": [
        "truck",
        "lorry"
    ],

    "bicycle": [
        "bicycle",
        "bike",
        "cycle"
    ],

    "motorcycle": [
        "motorcycle",
        "motorbike"
    ],

    "dog": ["dog"],

    "cat": ["cat"],

    "chair": ["chair"],

    "laptop": [
        "laptop",
        "computer"
    ],

    "cell phone": [
        "phone",
        "mobile",
        "cell phone"
    ],

    "handbag": [
        "handbag",
        "purse"
    ],

    "backpack": [
        "backpack",
        "rucksack"
    ],

    "suitcase": [
        "suitcase",
        "luggage"
    ],

    "bottle": ["bottle"],

    "sports ball": [
        "ball",
        "sports ball"
    ],

    "train": ["train"]

}


AURA_ACTIVITY_TERMS = [

    "standing",
    "walking",
    "running",
    "sitting",
    "entering",
    "leaving",
    "carrying",
    "holding",
    "riding",
    "opening",
    "closing"

]


AURA_ATTRIBUTE_TERMS = [

    "red",
    "blue",
    "green",
    "black",
    "white",
    "yellow",
    "pink",
    "brown",
    "wearing glasses",
    "wearing a hat",
    "wearing a backpack"

]


AURA_RELATION_TERMS = [

    "near",
    "next to",
    "beside",
    "behind",
    "in front of",
    "above",
    "below",
    "left of",
    "right of",
    "inside"

]


# ============================================================
# PART 6 — TEXT NORMALIZATION
# ============================================================

def normalize_aura_text(text):

    if not isinstance(text, str):
        return ""

    text = text.lower().strip()

    text = re.sub(
        r"[^a-z0-9\s]",
        " ",
        text
    )

    return re.sub(
        r"\s+",
        " ",
        text
    )


# ============================================================
# PART 7 — QUERY UNDERSTANDING
# ============================================================

def understand_search_request(query):

    normalized = normalize_aura_text(query)

    if not normalized:

        return {

            "success": False,

            "error": "Please enter a search description"

        }

    requested_objects = []

    for label, synonyms in AURA_OBJECT_TERMS.items():

        for synonym in synonyms:

            pattern = (
                r"\b"
                + re.escape(synonym)
                + r"\b"
            )

            if re.search(pattern, normalized):

                if label not in requested_objects:
                    requested_objects.append(label)

                break

    requested_activities = [

        term
        for term in AURA_ACTIVITY_TERMS

        if re.search(
            r"\b" + re.escape(term) + r"\b",
            normalized
        )

    ]

    requested_attributes = [

        term
        for term in AURA_ATTRIBUTE_TERMS

        if term in normalized

    ]

    requested_relations = [

        term
        for term in AURA_RELATION_TERMS

        if term in normalized

    ]

    return {

        "success": True,

        "original_query": query,

        "normalized_query": normalized,

        "requested_objects": requested_objects,

        "requested_activities": requested_activities,

        "requested_attributes": requested_attributes,

        "requested_relations": requested_relations,

        "requires_visual_understanding": bool(

            requested_activities
            or requested_attributes
            or requested_relations

        )

    }


# ============================================================
# PART 8 — OBJECT EVIDENCE VERIFICATION
# ============================================================

def evaluate_object_evidence(
    image_analysis,
    search_request
):

    if not isinstance(image_analysis, dict):

        return {
            "verified": False,
            "reason": "Invalid image analysis"
        }

    if not isinstance(search_request, dict):

        return {
            "verified": False,
            "reason": "Invalid search request"
        }

    if not image_analysis.get("success"):

        return {
            "verified": False,
            "reason": "Image analysis unsuccessful"
        }

    detected_objects = image_analysis.get(
        "object_analysis", {}
    ).get("objects", [])

    detected_labels = {

        str(item.get("label", "")).lower()

        for item in detected_objects

    }

    required_objects = search_request.get(
        "requested_objects",
        []
    )

    matched_objects = [

        label
        for label in required_objects

        if label in detected_labels

    ]

    missing_objects = [

        label
        for label in required_objects

        if label not in detected_labels

    ]

    objects_verified = (
        len(missing_objects) == 0
    )

    return {

        "verified": objects_verified,

        "matched_objects": matched_objects,

        "missing_objects": missing_objects,

        "detected_objects": sorted(
            detected_labels
        ),

        "activity_verification": (

            "Requires an action-recognition model"

            if search_request.get(
                "requested_activities"
            )

            else "Not requested"

        ),

        "attribute_verification": (

            "Requires visual attribute analysis"

            if search_request.get(
                "requested_attributes"
            )

            else "Not requested"

        ),

        "relation_verification": (

            "Requires spatial analysis"

            if search_request.get(
                "requested_relations"
            )

            else "Not requested"

        )

    }


# ============================================================
# PART 9 — FRAME-LEVEL QUERY ANALYSIS
# ============================================================

def analyze_frame_for_query(image, query):

    search_request = understand_search_request(
        query
    )

    if not search_request.get("success"):

        return {

            "success": False,

            "error": search_request.get("error")

        }

    image_analysis = analyze_image(image)

    if not image_analysis.get("success"):

        return {

            "success": False,

            "error": "Visual analysis could not be completed"

        }

    evidence = evaluate_object_evidence(

        image_analysis,

        search_request

    )

    return {

        "success": True,

        "aura_version": AURA_VERSION,

        "query": query,

        "detected_objects": evidence.get(
            "detected_objects",
            []
        ),

        "matched_objects": evidence.get(
            "matched_objects",
            []
        ),

        "missing_objects": evidence.get(
            "missing_objects",
            []
        ),

        "object_verified": evidence.get(
            "verified",
            False
        ),

        "activities": {

            "requested": search_request.get(
                "requested_activities",
                []
            ),

            "status": evidence.get(
                "activity_verification"
            )

        },

        "attributes": {

            "requested": search_request.get(
                "requested_attributes",
                []
            ),

            "status": evidence.get(
                "attribute_verification"
            )

        },

        "relations": {

            "requested": search_request.get(
                "requested_relations",
                []
            ),

            "status": evidence.get(
                "relation_verification"
            )

        },

        "image_information": image_analysis.get(
            "visual_information",
            {}
        )

    }


# ============================================================
# END OF HK AURA AI — UNIFIED VISUAL INTELLIGENCE
# ============================================================
