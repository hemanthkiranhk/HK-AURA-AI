
# ============================================================
# HK HYPERTECH — AURA AI
# VISUAL UNDERSTANDING ENGINE
# VERSION 4.0
# ONE VISION. ONE INTELLIGENCE.
# ============================================================

from typing import Any, Dict, List, Optional

import numpy as np
import cv2

from PIL import Image

from object_detection import detect_objects
from relationship_analysis import analyze_relationships
from aura_intelligence import understand_search_request


ENGINE_NAME = "HK HYPERTECH — AURA Visual Engine"
ENGINE_VERSION = "4.0"


# ============================================================
# IMAGE PREPARATION
# Internal NumPy format: OpenCV BGR
# ============================================================

def prepare_visual_input(
    image: Any
) -> Optional[np.ndarray]:

    if image is None:
        return None

    try:

        if isinstance(image, Image.Image):

            rgb = np.array(
                image.convert("RGB")
            )

            return cv2.cvtColor(
                rgb,
                cv2.COLOR_RGB2BGR
            )

        if isinstance(image, np.ndarray):

            if image.size == 0:
                return None

            array = image

            if array.ndim == 2:

                if array.dtype != np.uint8:
                    array = np.clip(
                        array, 0, 255
                    ).astype(np.uint8)

                return cv2.cvtColor(
                    array,
                    cv2.COLOR_GRAY2BGR
                )

            if array.ndim != 3:
                return None

            if array.shape[2] == 1:

                array = array[:, :, 0]

                return cv2.cvtColor(
                    array,
                    cv2.COLOR_GRAY2BGR
                )

            if array.shape[2] == 4:

                array = cv2.cvtColor(
                    array,
                    cv2.COLOR_BGRA2BGR
                )

            elif array.shape[2] != 3:
                return None

            if array.dtype != np.uint8:

                array = np.clip(
                    array, 0, 255
                ).astype(np.uint8)

            return np.ascontiguousarray(array)

        return None

    except Exception:
        return None


# ============================================================
# OBJECT DETECTION
# ============================================================

def detect_visual_objects(
    image: np.ndarray,
    confidence: float = 0.25
) -> Dict[str, Any]:

    if not isinstance(image, np.ndarray):

        return {
            "success": False,
            "objects": [],
            "error": "Invalid image array"
        }

    if image.size == 0:

        return {
            "success": False,
            "objects": [],
            "error": "Empty image"
        }

    try:

        confidence = float(confidence)

        if not 0.0 <= confidence <= 1.0:

            raise ValueError(
                "Confidence must be between 0 and 1"
            )

        detections = detect_objects(
            image,
            confidence=confidence
        )

        if not isinstance(detections, list):

            raise TypeError(
                "Object detector returned an invalid response"
            )

        validated = []

        for item in detections:

            if not isinstance(item, dict):
                continue

            label = item.get(
                "object",
                item.get("label", "")
            )

            if not label:
                continue

            try:

                score = float(
                    item.get("confidence", 0.0)
                )

            except (TypeError, ValueError):

                score = 0.0

            box = item.get("box")

            if (
                not isinstance(box, (list, tuple))
                or len(box) != 4
            ):
                continue

            try:

                box = [
                    float(value)
                    for value in box
                ]

            except (TypeError, ValueError):

                continue

            validated.append({

                "object": str(label).strip().lower(),

                "label": str(label).strip().lower(),

                "confidence": score,

                "box": box

            })

        return {

            "success": True,

            "objects": validated,

            "error": None

        }

    except Exception as error:

        return {

            "success": False,

            "objects": [],

            "error": str(error)

        }


# ============================================================
# SPATIAL RELATIONSHIP ANALYSIS
# ============================================================

def build_visual_relationships(
    detections: List[Dict[str, Any]]
) -> Dict[str, Any]:

    if not isinstance(detections, list):

        return {
            "success": False,
            "relationships": [],
            "error": "Invalid detections"
        }

    try:

        relationships = analyze_relationships(
            detections
        )

        if not isinstance(relationships, list):

            raise TypeError(
                "Relationship engine returned invalid data"
            )

        return {

            "success": True,

            "relationships": relationships,

            "error": None

        }

    except Exception as error:

        return {

            "success": False,

            "relationships": [],

            "error": str(error)

        }


# ============================================================
# VISUAL SUMMARY
# ============================================================

def extract_visual_summary(
    image: np.ndarray,
    detections: List[Dict[str, Any]]
) -> Dict[str, Any]:

    if not isinstance(image, np.ndarray):
        return {}

    if image.ndim < 2:
        return {}

    height, width = image.shape[:2]

    counts = {}

    for item in detections:

        if not isinstance(item, dict):
            continue

        label = str(
            item.get("object", "unknown")
        ).lower()

        counts[label] = counts.get(label, 0) + 1

    labels = sorted(counts.keys())

    return {

        "image_width": int(width),

        "image_height": int(height),

        "orientation": (
            "landscape" if width > height
            else "portrait" if height > width
            else "square"
        ),

        "detected_objects": labels,

        "object_count": sum(counts.values()),

        "object_counts": counts,

        "image_channels": (
            int(image.shape[2])
            if image.ndim == 3
            else 1
        )

    }


# ============================================================
# QUERY UNDERSTANDING
# ============================================================

def understand_visual_query(
    query: Optional[str]
) -> Dict[str, Any]:

    if not query:
        return {}

    try:

        result = understand_search_request(
            str(query).strip()
        )

        return (
            result
            if isinstance(result, dict)
            else {}
        )

    except Exception as error:

        return {
            "error": str(error)
        }


# ============================================================
# MAIN VISUAL UNDERSTANDING ENGINE
# ============================================================

def analyze_visual_content(
    image: Any,
    query: Optional[str] = None,
    confidence: float = 0.25
) -> Dict[str, Any]:

    prepared = prepare_visual_input(image)

    if prepared is None:

        return {

            "success": False,

            "engine": ENGINE_NAME,

            "version": ENGINE_VERSION,

            "error": "Invalid or unsupported image",

            "objects": [],

            "relationships": [],

            "summary": {},

            "search_request": {},

            "limitations": [
                "The input could not be converted into a supported image."
            ]

        }

    detection_result = detect_visual_objects(
        prepared,
        confidence=confidence
    )

    if not detection_result["success"]:

        return {

            "success": False,

            "engine": ENGINE_NAME,

            "version": ENGINE_VERSION,

            "error": detection_result.get("error"),

            "objects": [],

            "relationships": [],

            "summary": {},

            "search_request": understand_visual_query(
                query
            ),

            "limitations": [
                "Object detection failed.",
                "No reliable visual detection result is available."
            ]

        }

    detections = detection_result["objects"]

    relationship_result = build_visual_relationships(
        detections
    )

    relationships = relationship_result["relationships"]

    summary = extract_visual_summary(
        prepared,
        detections
    )

    search_request = understand_visual_query(
        query
    )

    limitations = [

        "Detection is limited to the installed model's supported classes.",

        "Spatial proximity does not prove physical interaction.",

        "A single image cannot establish movement over time.",

        "Walking, running and crossing require temporal action recognition.",

        "Clothing attributes require dedicated visual attribute verification.",

        "Object detection does not establish personal identity."

    ]

    if not relationship_result["success"]:

        limitations.append(
            "Relationship analysis failed; object detections remain available."
        )

    return {

        "success": True,

        "engine": ENGINE_NAME,

        "version": ENGINE_VERSION,

        "objects": detections,

        "relationships": relationships,

        "relationship_analysis_success": (
            relationship_result["success"]
        ),

        "summary": summary,

        "search_request": search_request,

        "limitations": limitations,

        "diagnostics": {

            "object_detection": "success",

            "relationship_analysis": (
                "success"
                if relationship_result["success"]
                else "failed"
            ),

            "query_understanding": (
                "success"
                if not search_request.get("error")
                else "failed"
            )

        }

    }


# ============================================================
# VIDEO FRAME ANALYSIS
# ============================================================

def analyze_video_frames(
    frames: List[Any],
    query: Optional[str] = None,
    confidence: float = 0.25
) -> List[Dict[str, Any]]:

    if not isinstance(frames, (list, tuple)):
        return []

    results = []

    for index, frame in enumerate(frames):

        try:

            if isinstance(frame, dict):

                image = None

                for key in (
                    "image",
                    "frame",
                    "img",
                    "original_frame",
                    "annotated_image"
                ):

                    if frame.get(key) is not None:

                        image = frame[key]

                        break

                video_name = frame.get(
                    "video",
                    frame.get(
                        "video_name",
                        "Unknown video"
                    )
                )

                timestamp = frame.get(
                    "timestamp",
                    frame.get("time", 0)
                )

            else:

                image = frame

                video_name = "Unknown video"

                timestamp = 0

            if image is None:
                continue

            analysis = analyze_visual_content(
                image,
                query=query,
                confidence=confidence
            )

            results.append({

                "frame_index": index,

                "video": video_name,

                "timestamp": timestamp,

                "success": analysis.get("success", False),

                "analysis": analysis

            })

        except Exception as error:

            results.append({

                "frame_index": index,

                "video": "Unknown video",

                "timestamp": 0,

                "success": False,

                "error": str(error),

                "analysis": {}

            })

    return results


# ============================================================
# MODULE HEALTH CHECK
# ============================================================

def visual_engine_status() -> Dict[str, Any]:

    return {

        "engine": ENGINE_NAME,

        "version": ENGINE_VERSION,

        "object_detection": callable(
            detect_objects
        ),

        "relationship_analysis": callable(
            analyze_relationships
        ),

        "query_understanding": callable(
            understand_search_request
        ),

        "status": "available_not_runtime_tested",

        "runtime_validation": (
            "A real image inference test is required "
            "to confirm model availability."
        )

            }
                    
