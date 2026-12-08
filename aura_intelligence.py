# ============================================================
# HK HYPERTECH — AURA AI
# INTELLIGENCE AND QUERY UNDERSTANDING
# VERSION 6.2
# ============================================================

from __future__ import annotations

import re
import logging
from typing import Any, Dict, List

import cv2
import numpy as np
from PIL import Image

ENGINE_NAME = "AURA INTELLIGENCE"
ENGINE_VERSION = "6.2"

logger = logging.getLogger("HK_AURA_INTELLIGENCE")


# ============================================================
# OPTIONAL MODULE CONNECTIONS
# ============================================================

try:
    from object_detection import detect_objects

    OBJECT_DETECTION_AVAILABLE = True
    OBJECT_DETECTION_ERROR = None

except Exception as error:
    detect_objects = None
    OBJECT_DETECTION_AVAILABLE = False
    OBJECT_DETECTION_ERROR = str(error)


try:
    from query_planner import plan_query

    QUERY_PLANNER_AVAILABLE = True
    QUERY_PLANNER_ERROR = None

except Exception as error:
    plan_query = None
    QUERY_PLANNER_AVAILABLE = False
    QUERY_PLANNER_ERROR = str(error)


# ============================================================
# OBJECT VOCABULARY
# ============================================================

AURA_OBJECT_TERMS = {
    "person": [
        "person", "people", "human", "man", "woman",
        "girl", "girls", "boy", "boys", "someone",
        "somebody", "individual", "pedestrian"
    ],
    "car": ["car", "cars", "automobile"],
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
        "sunglasses", "sun glasses",
        "cooling glass", "cooling glasses",
        "dark glasses"
    ],
    "scissors": ["scissors"],
    "remote": ["remote control"],
    "banana": ["banana"],
    "apple": ["apple"],
    "sandwich": ["sandwich"],
    "pizza": ["pizza"],
    "horse": ["horse"],
    "bird": ["bird"],
    "motor vehicle": ["motor vehicle"],
    "bench": ["bench"],
    "table": ["table"],
    "door": ["door"],
    "window": ["window"],
    "street": ["street", "road", "roadway"],
    "building": ["building"],
    "tree": ["tree"],
    "traffic sign": ["traffic sign", "road sign"]
}


# ============================================================
# OBJECT ALIASES
# ============================================================

OBJECT_ALIASES = {
    "people": ["person"],
    "human": ["person"],
    "man": ["person"],
    "woman": ["person"],
    "girl": ["person"],
    "boy": ["person"],
    "pedestrian": ["person"],
    "bag": ["handbag", "backpack", "suitcase"],
    "vehicle": ["car", "bus", "truck", "motorcycle", "bicycle"],
    "phone": ["cell phone"],
    "mobile": ["cell phone"],
    "computer": ["laptop"]
}


# ============================================================
# VISUAL ATTRIBUTES
# ============================================================

AURA_ATTRIBUTES = [
    "red", "blue", "green", "black", "white",
    "yellow", "orange", "pink", "purple", "brown",
    "gray", "grey", "dark", "light",
    "small", "large", "big", "long", "short",
    "bright", "striped", "spotted", "printed",
    "transparent", "colorful", "multicolored"
]

ATTRIBUTE_CATEGORIES = {
    "color": [
        "red", "blue", "green", "black", "white",
        "yellow", "orange", "pink", "purple",
        "brown", "gray", "grey"
    ],
    "appearance": [
        "dark", "light", "bright", "striped",
        "spotted", "printed", "transparent",
        "colorful", "multicolored"
    ],
    "size": [
        "small", "large", "big", "long", "short"
    ]
}


# ============================================================
# ACTIVITY VOCABULARY
# ============================================================

ACTIVITY_GROUPS = {
    "standing": ["standing", "stand", "stands", "stood", "standstill"],
    "walking": ["walking", "walk", "walks", "walked", "strolling"],
    "running": ["running", "run", "runs", "ran", "jogging", "jog"],
    "sitting": ["sitting", "sit", "sits", "sat", "seated"],
    "carrying": ["carrying", "carry", "carries", "carried"],
    "holding": ["holding", "hold", "holds", "held"],
    "riding": ["riding", "ride", "rides", "rode"],
    "entering": ["entering", "enter", "enters", "entered"],
    "leaving": ["leaving", "leave", "leaves", "left"],
    "opening": ["opening", "open", "opens", "opened"],
    "closing": ["closing", "close", "closes", "closed"],
    "looking": ["looking", "look", "looks", "looked"],
    "talking": ["talking", "talk", "talks", "spoke", "speaking", "speaks"],
    "using": ["using", "use", "uses", "used"],
    "wearing": ["wearing", "wear", "wears", "wore"],
    "reaching": ["reaching", "reach", "reaches"],
    "bending": ["bending", "bend", "bends", "bent"],
    "jumping": ["jumping", "jump", "jumps", "jumped"],
    "waiting": ["waiting", "wait", "waits", "waited"],
    "crossing": ["crossing", "cross", "crosses", "crossed"],
    "following": ["following", "follow", "follows", "followed"],
    "waving": ["waving", "wave", "waves", "waved"],
    "dancing": ["dancing", "dance", "dances", "danced"],
    "cycling": ["cycling", "cycle", "cycles"],
    "driving": ["driving", "drive", "drives", "drove"],
    "eating": ["eating", "eat", "eats", "ate"],
    "drinking": ["drinking", "drink", "drinks", "drank"],
    "sleeping": ["sleeping", "sleep", "sleeps", "slept"],
    "climbing": ["climbing", "climb", "climbs", "climbed"]
}


# ============================================================
# RELATIONSHIPS
# ============================================================

AURA_RELATION_TERMS = [
    "next to", "in front of", "in front",
    "behind", "beside", "between", "near",
    "inside", "outside", "under", "above",
    "below", "with", "on top of", "across from",
    "to the left of", "to the right of",
    "holding", "carrying", "following"
]


# ============================================================
# QUERY NORMALIZATION
# ============================================================

def normalize_query(query: str) -> str:
    if query is None:
        return ""

    query = str(query).lower().strip()
    query = re.sub(r"[^a-z0-9\s-]", " ", query)

    return re.sub(r"\s+", " ", query).strip()


def contains_phrase(text: str, phrase: str) -> bool:
    if not text or not phrase:
        return False

    pattern = r"(?<!\w)" + re.escape(phrase) + r"(?!\w)"
    return bool(re.search(pattern, text))


# ============================================================
# VOCABULARY MATCHING
# ============================================================

def extract_object_terms(normalized: str) -> List[str]:
    requested = []

    for object_name, synonyms in AURA_OBJECT_TERMS.items():
        if any(contains_phrase(normalized, synonym) for synonym in synonyms):
            requested.append(object_name)

    return list(dict.fromkeys(requested))


def extract_activity_terms(normalized: str) -> List[str]:
    requested = []

    for activity, synonyms in ACTIVITY_GROUPS.items():
        if any(contains_phrase(normalized, synonym) for synonym in synonyms):
            requested.append(activity)

    return requested


def extract_attributes(normalized: str) -> List[str]:
    return [
        attribute for attribute in AURA_ATTRIBUTES
        if contains_phrase(normalized, attribute)
    ]


def extract_relationships(normalized: str) -> List[str]:
    return [
        relation for relation in AURA_RELATION_TERMS
        if contains_phrase(normalized, relation)
    ]


# ============================================================
# QUERY CLASSIFICATION
# ============================================================

def classify_query(objects, activities, attributes, relationships):
    active = []

    if objects:
        active.append("object")
    if activities:
        active.append("activity")
    if attributes:
        active.append("attribute")
    if relationships:
        active.append("relationship")

    if not active:
        return "general_visual_search"

    if len(active) > 1:
        return "combined_visual_search"

    return {
        "object": "object_search",
        "activity": "activity_search",
        "attribute": "visual_attribute_search",
        "relationship": "spatial_relationship_search"
    }[active[0]]


# ============================================================
# NATURAL LANGUAGE UNDERSTANDING
# ============================================================

def understand_search_request(query: str) -> Dict[str, Any]:
    normalized = normalize_query(query)

    if not normalized:
        return {
            "engine": ENGINE_NAME,
            "version": ENGINE_VERSION,
            "original_query": str(query or ""),
            "normalized_query": "",
            "query_type": "empty",
            "requested_objects": [],
            "requested_activities": [],
            "requested_attributes": [],
            "requested_relations": [],
            "requested_colors": [],
            "requested_visible_descriptors": [],
            "requires_visual_understanding": False,
            "requires_object_detection": False,
            "requires_pose_analysis": False,
            "requires_action_recognition": False,
            "requires_relationship_analysis": False,
            "requires_attribute_analysis": False,
            "verification_policy": {},
            "automatic_verification_available": {}
        }

    objects = extract_object_terms(normalized)
    activities = extract_activity_terms(normalized)
    attributes = extract_attributes(normalized)
    relationships = extract_relationships(normalized)

    planner_data = {}

    if QUERY_PLANNER_AVAILABLE and callable(plan_query):
        try:
            planner_data = plan_query(query)
            if not isinstance(planner_data, dict):
                planner_data = {}
        except Exception as error:
            logger.warning("Query planner failed: %s", error)
            planner_data = {}

    planner_objects = planner_data.get("requested_objects", [])
    if isinstance(planner_objects, list):
        objects = list(dict.fromkeys(
            objects + [
                str(item).lower().strip()
                for item in planner_objects
                if str(item).strip()
            ]
        ))

    planner_activities = planner_data.get("requested_activities", [])
    if isinstance(planner_activities, list):
        activities = list(dict.fromkeys(
            activities + [
                str(item).lower().strip()
                for item in planner_activities
                if str(item).strip()
            ]
        ))

    planner_colors = planner_data.get("requested_colors", [])
    if not isinstance(planner_colors, list):
        planner_colors = []

    colors = list(dict.fromkeys(
        [
            item for item in attributes
            if item in ATTRIBUTE_CATEGORIES["color"]
        ] + [
            str(item).lower().strip()
            for item in planner_colors
            if str(item).strip()
        ]
    ))

    planner_relations = planner_data.get("requested_relations", [])
    if isinstance(planner_relations, list):
        relationships = list(dict.fromkeys(
            relationships + [
                str(item).lower().strip()
                for item in planner_relations
                if str(item).strip()
            ]
        ))

    visible_descriptors = planner_data.get("visible_descriptors", [])
    if not isinstance(visible_descriptors, list):
        visible_descriptors = []

    pose_activities = {
        "standing", "walking", "running",
        "sitting", "bending", "jumping"
    }

    query_type = classify_query(
        objects, activities, attributes, relationships
    )

    return {
        "engine": ENGINE_NAME,
        "version": ENGINE_VERSION,
        "original_query": str(query),
        "normalized_query": normalized,
        "query_type": query_type,
        "requested_objects": objects,
        "requested_activities": activities,
        "requested_attributes": attributes,
        "requested_colors": colors,
        "requested_visible_descriptors": visible_descriptors,
        "requested_relations": relationships,
        "object_aliases": {
            item: OBJECT_ALIASES[item]
            for item in objects
            if item in OBJECT_ALIASES
        },
        "requires_visual_understanding": True,
        "requires_object_detection": bool(objects),
        "requires_pose_analysis": bool(
            set(activities).intersection(pose_activities)
        ),
        "requires_action_recognition": bool(activities),
        "requires_relationship_analysis": bool(relationships),
        "requires_attribute_analysis": bool(
            attributes or colors or visible_descriptors
        ),
        "verification_policy": {
            "objects": "object_detector",
            "activities": "temporal_evidence",
            "attributes": "attribute_analysis",
            "relationships": "spatial_analysis"
        },
        "automatic_verification_available": {
            "objects": OBJECT_DETECTION_AVAILABLE,
            "activities": False,
            "attributes": False,
            "relationships": False
        },
        "query_planner_available": QUERY_PLANNER_AVAILABLE
    }


# ============================================================
# END OF PART 1/3
# ============================================================

# ============================================================
# IMAGE PREPARATION
# ============================================================

def prepare_image(image):

    if image is None:
        raise ValueError("Image is empty.")

    if isinstance(image, Image.Image):

        image = np.asarray(image.convert("RGB"))
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    elif isinstance(image, np.ndarray):

        if image.size == 0:
            raise ValueError("Image array is empty.")

        if image.ndim == 2:

            image = cv2.cvtColor(
                image,
                cv2.COLOR_GRAY2BGR
            )

        elif image.ndim == 3 and image.shape[2] == 4:

            image = cv2.cvtColor(
                image,
                cv2.COLOR_BGRA2BGR
            )

        elif image.ndim == 3 and image.shape[2] == 3:
            pass

        else:
            raise ValueError("Unsupported image dimensions.")

    else:
        raise TypeError(
            "Image must be a PIL image or NumPy array."
        )

    if image.dtype != np.uint8:

        image = np.nan_to_num(
            image,
            nan=0.0,
            posinf=255.0,
            neginf=0.0
        )

        maximum = float(np.max(image)) if image.size else 0.0

        if maximum <= 1.0:
            image = image * 255.0

        image = np.clip(
            image, 0, 255
        ).astype(np.uint8)

    return np.ascontiguousarray(image)


# ============================================================
# OBJECT DETECTION
# ============================================================

def analyze_objects(
    image,
    confidence=0.25
):

    if not OBJECT_DETECTION_AVAILABLE or not callable(detect_objects):

        return {
            "success": False,
            "objects": [],
            "count": 0,
            "error": OBJECT_DETECTION_ERROR or
                     "Object detection module is unavailable."
        }

    try:

        prepared = prepare_image(image)

        confidence = float(confidence)

        if not 0.0 <= confidence <= 1.0:
            raise ValueError(
                "Confidence must be between 0 and 1."
            )

        detections = detect_objects(
            prepared,
            confidence=confidence
        )

        if not isinstance(detections, list):
            detections = []

        return {
            "success": True,
            "objects": detections,
            "count": len(detections),
            "error": None
        }

    except Exception as error:

        logger.exception("Object analysis failed.")

        return {
            "success": False,
            "objects": [],
            "count": 0,
            "error": str(error)
        }


# ============================================================
# OBJECT NAME NORMALIZATION
# ============================================================

def _normalize_object_name(value):

    normalized = normalize_query(value)

    for canonical, synonyms in AURA_OBJECT_TERMS.items():

        if normalized == canonical:
            return canonical

        if normalized in [
            normalize_query(item)
            for item in synonyms
        ]:
            return canonical

    return normalized


# ============================================================
# OBJECT EQUIVALENTS
# ============================================================

def _object_equivalents(value):

    normalized = normalize_query(value)

    canonical = _normalize_object_name(normalized)

    equivalents = {
        normalized,
        canonical
    }

    aliases = OBJECT_ALIASES.get(normalized)

    if aliases is None:
        aliases = OBJECT_ALIASES.get(canonical, [])

    if isinstance(aliases, str):
        aliases = [aliases]

    for alias in aliases or []:

        alias_name = _normalize_object_name(alias)

        equivalents.add(normalize_query(alias))
        equivalents.add(alias_name)

    # A broad bag query can match any supported bag category.
    if normalized in {"bag", "bags"} or canonical == "bag":

        equivalents.update({
            "bag",
            "handbag",
            "backpack",
            "suitcase"
        })

    # A broad vehicle query can match common vehicle classes.
    if normalized == "vehicle":

        equivalents.update({
            "vehicle",
            "car",
            "bus",
            "truck",
            "motorcycle",
            "bicycle"
        })

    return equivalents


# ============================================================
# OBJECT EVIDENCE NORMALIZATION
# ============================================================

def evaluate_object_evidence(
    requested_objects,
    detections
):

    requested_objects = requested_objects or []
    detections = detections or []

    detected_names = set()

    for detection in detections:

        if not isinstance(detection, dict):
            continue

        name = (
            detection.get("object")
            or detection.get("label")
            or detection.get("class_name")
            or ""
        )

        if not name:
            continue

        detected_names.update(
            _object_equivalents(name)
        )

    matched = []
    missing = []

    for requested in requested_objects:

        requested_equivalents = _object_equivalents(
            requested
        )

        if requested_equivalents.intersection(detected_names):
            matched.append(requested)
        else:
            missing.append(requested)

    total = len(requested_objects)

    score = (
        len(matched) / total
        if total else 0.0
    )

    return {
        "available": True,
        "requested": list(requested_objects),
        "matched": matched,
        "missing": missing,
        "score": score,
        "verified": bool(total and not missing),
        "verification_status": (
            "verified" if total and not missing
            else "partial" if matched
            else "not_verified"
        ),
        "detected_objects": sorted(detected_names)
    }


# ============================================================
# VISUAL DESCRIPTION
# ============================================================

def describe_visual_content(
    detections,
    image_shape=None
):

    counts = {}

    for detection in detections or []:

        if not isinstance(detection, dict):
            continue

        name = (
            detection.get("object")
            or detection.get("label")
            or detection.get("class_name")
        )

        if not name:
            continue

        name = _normalize_object_name(name)

        counts[name] = counts.get(name, 0) + 1

    descriptions = []

    for name, count in sorted(counts.items()):

        descriptions.append({
            "object": name,
            "count": count
        })

    height = None
    width = None

    if image_shape is not None:

        try:

            height = int(image_shape[0])
            width = int(image_shape[1])

        except (TypeError, ValueError, IndexError):
            height = None
            width = None

    return {
        "object_count": sum(counts.values()),
        "unique_object_count": len(counts),
        "objects": descriptions,
        "image_height": height,
        "image_width": width,
        "description": (
            ", ".join(
                f"{item['count']} {item['object']}"
                for item in descriptions
            )
            if descriptions
            else "No supported objects detected."
        )
    }


# ============================================================
# END OF PART 2/3
# ============================================================

# ============================================================
# COMPLETE IMAGE ANALYSIS
# ============================================================

def analyze_image(
    image,
    confidence=0.25
):

    try:

        prepared = prepare_image(image)

        detection_report = analyze_objects(
            prepared,
            confidence=confidence
        )

        detections = detection_report.get(
            "objects", []
        )

        description = describe_visual_content(
            detections,
            prepared.shape
        )

        return {
            "success": detection_report["success"],
            "engine": ENGINE_NAME,
            "version": ENGINE_VERSION,
            "objects": detections,
            "object_count": len(detections),
            "description": description,
            "diagnostics": {
                "object_detection_available": OBJECT_DETECTION_AVAILABLE,
                "object_detection_success": detection_report["success"],
                "error": detection_report.get("error")
            }
        }

    except Exception as error:

        logger.exception("Image analysis failed.")

        return {
            "success": False,
            "engine": ENGINE_NAME,
            "version": ENGINE_VERSION,
            "objects": [],
            "object_count": 0,
            "description": describe_visual_content([]),
            "error": str(error)
        }


# ============================================================
# FRAME ANALYSIS FOR SEARCH
# ============================================================

def analyze_frame_for_query(
    image,
    query,
    confidence=0.25
):

    search_request = understand_search_request(query)

    image_report = analyze_image(
        image,
        confidence=confidence
    )

    detections = image_report.get("objects", [])

    requested_objects = search_request.get(
        "requested_objects", []
    )

    object_report = evaluate_object_evidence(
        requested_objects,
        detections
    )

    return {
        "success": image_report.get("success", False),
        "engine": ENGINE_NAME,
        "version": ENGINE_VERSION,
        "query": str(query or ""),
        "search_request": search_request,
        "objects": detections,
        "object_evidence": object_report,
        "visual_description": image_report.get(
            "description", {}
        ),
        "verification": {
            "objects": object_report.get(
                "verification_status", "not_verified"
            ),
            "activities": "not_verified",
            "attributes": "not_verified",
            "relationships": "not_verified"
        },
        "limitations": [
            "Object detection does not establish identity.",
            "Object presence does not prove holding or carrying.",
            "Spatial proximity alone does not prove interaction.",
            "Clothing attributes require a dedicated visual attribute model.",
            "Activity requires temporal evidence across video frames.",
            "Appearance does not establish a person's gender or identity."
        ]
    }


# ============================================================
# ENGINE STATUS
# ============================================================

def intelligence_engine_status():

    return {
        "engine": ENGINE_NAME,
        "version": ENGINE_VERSION,
        "status": "ready",
        "modules": {
            "object_detection": {
                "available": OBJECT_DETECTION_AVAILABLE,
                "callable": callable(detect_objects),
                "error": OBJECT_DETECTION_ERROR
            },
            "query_planner": {
                "available": QUERY_PLANNER_AVAILABLE,
                "callable": callable(plan_query),
                "error": QUERY_PLANNER_ERROR
            }
        },
        "capabilities": {
            "natural_language_query_parsing": True,
            "object_vocabulary_matching": True,
            "object_evidence_evaluation": True,
            "visual_description": True,
            "image_preparation": True
        },
        "limitations": [
            "Module availability does not guarantee model inference success.",
            "Object detection depends on the configured detector.",
            "Clothing and accessory recognition are not fully implemented here.",
            "Activity recognition is not performed by this module.",
            "Relationship verification requires a separate analysis module."
        ]
    }


# ============================================================
# BACKWARD-COMPATIBILITY WRAPPERS
# ============================================================

def understand_query(query):
    return understand_search_request(query)


def analyze_frame(image):
    return analyze_image(image)


def get_intelligence_status():
    return intelligence_engine_status()


# ============================================================
# END OF HK AURA INTELLIGENCE V6.2
# ============================================================

