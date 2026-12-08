
# ============================================================
# HK HYPERTECH — AURA AI
# INTELLIGENCE AND QUERY UNDERSTANDING
# VERSION 5.0
# ONE VISION. ONE INTELLIGENCE.
# ============================================================

import re
import cv2
import numpy as np

from PIL import Image
from typing import Any, Dict, List


ENGINE_NAME = "AURA INTELLIGENCE"
ENGINE_VERSION = "5.0"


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
    "vehicle": [
        "car", "bus", "truck",
        "motorcycle", "bicycle"
    ],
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
    "standing": [
        "standing", "stand", "stands", "stood",
        "standstill"
    ],
    "walking": [
        "walking", "walk", "walks", "walked",
        "strolling"
    ],
    "running": [
        "running", "run", "runs", "ran",
        "jogging", "jog"
    ],
    "sitting": [
        "sitting", "sit", "sits", "sat",
        "seated"
    ],
    "carrying": [
        "carrying", "carry", "carries",
        "carried"
    ],
    "holding": [
        "holding", "hold", "holds", "held"
    ],
    "riding": [
        "riding", "ride", "rides", "rode"
    ],
    "entering": [
        "entering", "enter", "enters", "entered"
    ],
    "leaving": [
        "leaving", "leave", "leaves", "left"
    ],
    "opening": [
        "opening", "open", "opens", "opened"
    ],
    "closing": [
        "closing", "close", "closes", "closed"
    ],
    "looking": [
        "looking", "look", "looks", "looked"
    ],
    "talking": [
        "talking", "talk", "talks", "spoke",
        "speaking", "speaks"
    ],
    "using": [
        "using", "use", "uses", "used"
    ],
    "wearing": [
        "wearing", "wear", "wears", "wore"
    ],
    "reaching": [
        "reaching", "reach", "reaches"
    ],
    "bending": [
        "bending", "bend", "bends", "bent"
    ],
    "jumping": [
        "jumping", "jump", "jumps", "jumped"
    ],
    "waiting": [
        "waiting", "wait", "waits", "waited"
    ],
    "crossing": [
        "crossing", "cross", "crosses", "crossed"
    ],
    "following": [
        "following", "follow", "follows", "followed"
    ],
    "waving": [
        "waving", "wave", "waves", "waved"
    ],
    "dancing": [
        "dancing", "dance", "dances", "danced"
    ],
    "cycling": [
        "cycling", "cycle", "cycles"
    ],
    "driving": [
        "driving", "drive", "drives", "drove"
    ],
    "eating": [
        "eating", "eat", "eats", "ate"
    ],
    "drinking": [
        "drinking", "drink", "drinks", "drank"
    ],
    "sleeping": [
        "sleeping", "sleep", "sleeps", "slept"
    ],
    "climbing": [
        "climbing", "climb", "climbs", "climbed"
    ]
}


# ============================================================
# RELATIONSHIPS
# ============================================================

AURA_RELATION_TERMS = [
    "next to", "in front of", "in front",
    "behind", "beside", "between",
    "near", "inside", "outside",
    "under", "above", "below",
    "with", "on top of", "across from",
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

    query = re.sub(
        r"[^a-z0-9\s-]",
        " ",
        query
    )

    query = re.sub(
        r"\s+",
        " ",
        query
    )

    return query.strip()


def contains_phrase(
    text: str,
    phrase: str
) -> bool:

    if not text or not phrase:
        return False

    pattern = (
        r"(?<!\w)"
        + re.escape(phrase)
        + r"(?!\w)"
    )

    return bool(
        re.search(pattern, text)
    )


# ============================================================
# VOCABULARY MATCHING
# ============================================================

def extract_object_terms(
    normalized: str
) -> List[str]:

    requested = []

    for object_name, synonyms in AURA_OBJECT_TERMS.items():

        if any(
            contains_phrase(normalized, synonym)
            for synonym in synonyms
        ):

            requested.append(object_name)

    return list(dict.fromkeys(requested))


def extract_activity_terms(
    normalized: str
) -> List[str]:

    requested = []

    for activity, synonyms in ACTIVITY_GROUPS.items():

        if any(
            contains_phrase(normalized, synonym)
            for synonym in synonyms
        ):

            requested.append(activity)

    return requested


def extract_attributes(
    normalized: str
) -> List[str]:

    return [
        attribute
        for attribute in AURA_ATTRIBUTES
        if contains_phrase(normalized, attribute)
    ]


def extract_relationships(
    normalized: str
) -> List[str]:

    return [
        relation
        for relation in AURA_RELATION_TERMS
        if contains_phrase(normalized, relation)
    ]


# ============================================================
# QUERY CLASSIFICATION
# ============================================================

def classify_query(
    objects,
    activities,
    attributes,
    relationships
):

    if activities and relationships:
        return "activity_and_relationship_search"

    if activities:
        return "activity_search"

    if attributes:
        return "visual_attribute_search"

    if relationships:
        return "spatial_relationship_search"

    if objects:
        return "object_search"

    return "general_visual_search"


# ============================================================
# NATURAL LANGUAGE UNDERSTANDING
# ============================================================

def understand_search_request(
    query: str
) -> Dict[str, Any]:

    normalized = normalize_query(query)

    if not normalized:

        return {
            "normalized_query": "",
            "requested_objects": [],
            "requested_activities": [],
            "requested_attributes": [],
            "requested_relations": [],
            "query_type": "empty",
            "requires_visual_understanding": False,
            "requires_object_detection": False,
            "requires_pose_analysis": False,
            "requires_action_recognition": False,
            "requires_relationship_analysis": False,
            "requires_attribute_analysis": False
        }

    objects = extract_object_terms(normalized)

    activities = extract_activity_terms(normalized)

    attributes = extract_attributes(normalized)

    relationships = extract_relationships(normalized)

    query_type = classify_query(
        objects,
        activities,
        attributes,
        relationships
    )

    pose_activities = {
        "standing",
        "walking",
        "running",
        "sitting",
        "bending",
        "jumping"
    }

    return {

        "engine": ENGINE_NAME,
        "version": ENGINE_VERSION,

        "original_query": str(query),

        "normalized_query": normalized,

        "query_type": query_type,

        "requested_objects": objects,

        "requested_activities": activities,

        "requested_attributes": attributes,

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

        "requires_action_recognition": bool(
            activities
        ),

        "requires_relationship_analysis": bool(
            relationships
        ),

        "requires_attribute_analysis": bool(
            attributes
        ),

        "verification_policy": {
            "objects": "object_detector",
            "activities": "temporal_action_model",
            "attributes": "visual_attribute_model",
            "relationships": "spatial_analysis"
        },

        "automatic_verification_available": {
            "objects": True,
            "activities": False,
            "attributes": False,
            "relationships": False
        }

    }


# ============================================================
# IMAGE PREPARATION
# Internal NumPy format: OpenCV BGR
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

                if image.dtype != np.uint8:
                    image = np.clip(
                        image, 0, 255
                    ).astype(np.uint8)

                return cv2.cvtColor(
                    image,
                    cv2.COLOR_GRAY2BGR
                )

            if image.ndim != 3:
                return None

            if image.shape[2] == 4:

                image = cv2.cvtColor(
                    image,
                    cv2.COLOR_BGRA2BGR
                )

            elif image.shape[2] == 1:

                image = cv2.cvtColor(
                    image[:, :, 0],
                    cv2.COLOR_GRAY2BGR
                )

            elif image.shape[2] != 3:
                return None

            if image.dtype != np.uint8:
                image = np.clip(
                    image, 0, 255
                ).astype(np.uint8)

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

        confidence = float(confidence)

        if not 0.0 <= confidence <= 1.0:
            raise ValueError(
                "Confidence must be between 0 and 1"
            )

        detections = detect_objects(
            prepared,
            confidence=confidence
        )

        if not isinstance(detections, list):
            detections = []

        normalized_objects = []

        for item in detections:

            if not isinstance(item, dict):
                continue

            label = item.get(
                "object",
                item.get(
                    "label",
                    item.get("name", "")
                )
            )

            if not label:
                continue

            try:
                score = float(
                    item.get("confidence", 0.0)
                )
            except (TypeError, ValueError):
                score = 0.0

            normalized_objects.append({

                "label": str(label).lower().strip(),

                "confidence": score,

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

    if (
        not isinstance(analysis, dict)
        or not analysis.get("success")
    ):

        return {
            "verified": False,
            "detected_objects": [],
            "missing_objects": list(requested_objects or []),
            "reason": "Object analysis unavailable"
        }

    detected = {

        str(item.get("label", "")).lower()

        for item in analysis.get("objects", [])

        if isinstance(item, dict)

    }

    missing = []

    for requested in requested_objects or []:

        requested = str(requested).lower().strip()

        accepted = set(
            OBJECT_ALIASES.get(
                requested,
                [requested]
            )
        )

        accepted.add(requested)

        if not detected.intersection(accepted):
            missing.append(requested)

    return {

        "verified": not missing,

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

def describe_visual_content(
    image: Any
) -> Dict[str, Any]:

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

def analyze_image(
    image: Any
) -> Dict[str, Any]:

    object_data = analyze_objects(image)

    visual_data = describe_visual_content(image)

    return {

        "success": object_data["success"],

        "objects": object_data["objects"],

        "visual": visual_data,

        "error": object_data.get("error"),

        "engine": ENGINE_NAME,

        "version": ENGINE_VERSION

    }


# ============================================================
# FRAME ANALYSIS FOR QUERY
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
            "Query interpretation is complete. "
            "Activity, attribute and relationship "
            "verification require dedicated models "
            "or additional evidence."
        )

    }


# ============================================================
# ENGINE HEALTH
# ============================================================

def intelligence_engine_status():

    return {

        "engine": ENGINE_NAME,

        "version": ENGINE_VERSION,

        "query_understanding": callable(
            understand_search_request
        ),

        "object_detection": callable(
            detect_objects
        ),

        "status": "available_not_runtime_tested"

}
