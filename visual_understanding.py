
# ============================================================
# HK HYPERTECH — AURA AI
# VISUAL UNDERSTANDING ENGINE
# VERSION 3.0
# ONE VISION. ONE INTELLIGENCE.
# ============================================================

from typing import Any, Dict, List, Optional

import numpy as np
import cv2

from PIL import Image

from object_detection import detect_objects
from relationship_analysis import analyze_relationships
from aura_intelligence import understand_search_request


ENGINE_NAME = "HK AURA AI Visual Understanding Engine"
ENGINE_VERSION = "3.0"


# ============================================================
# IMAGE PREPARATION
# Internal image format: OpenCV BGR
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
) -> List[Dict[str, Any]]:

    if not isinstance(image, np.ndarray):
        return []

    if image.size == 0:
        return []

    try:

        confidence = float(confidence)

        if not 0.0 <= confidence <= 1.0:
            return []

        detections = detect_objects(
            image,
            confidence=confidence
        )

        if not isinstance(detections, list):
            return []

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

            box = item.get("box", [])

            if not isinstance(box, (list, tuple)):
                box = []

            validated.append({
                "object": str(label).strip().lower(),
                "label": str(label).strip().lower(),
                "confidence": score,
                "box": list(box)
            })

        return validated

    except Exception:
        return []


# ============================================================
# SPATIAL RELATIONSHIP ANALYSIS
# ============================================================

def build_visual_relationships(
    detections: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:

    if not isinstance(detections, list):
        return []

    try:

        relationships = analyze_relationships(
            detections
        )

        if isinstance(relationships, list):
            return relationships

        return []

    except Exception:
        return []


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

    labels = sorted({
        str(
            item.get(
                "object",
                item.get("label", "unknown")
            )
        ).lower()
        for item in detections
        if isinstance(item, dict)
    })

    counts = {}

    for item in detections:

        if not isinstance(item, dict):
            continue

        label = str(
            item.get(
                "object",
                item.get("label", "unknown")
            )
        ).lower()

        counts[label] = counts.get(label, 0) + 1

    orientation = (
        "landscape" if width > height
        else "portrait" if height > width
        else "square"
    )

    return {
        "image_width": int(width),
        "image_height": int(height),
        "orientation": orientation,
        "detected_objects": labels,
        "object_count": len(detections),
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

        if isinstance(result, dict):
            return result

        return {}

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
            "error": "Invalid or unsupported image",
            "objects": [],
            "relationships": [],
            "summary": {},
            "search_request": {},
            "limitations": [
                "The input could not be converted into a supported image."
            ]
        }

    try:

        detections = detect_visual_objects(
            prepared,
            confidence=confidence
        )

        relationships = build_visual_relationships(
            detections
        )

        summary = extract_visual_summary(
            prepared,
            detections
        )

        search_request = understand_visual_query(
            query
        )

        return {

            "success": True,

            "engine": ENGINE_NAME,

            "version": ENGINE_VERSION,

            "objects": detections,

            "relationships": relationships,

            "summary": summary,

            "search_request": search_request,

            "limitations": [
                "Object detection is limited to the classes supported by the installed model.",
                "Spatial proximity does not establish physical interaction.",
                "Single-frame analysis cannot reliably establish movement over time.",
                "Walking, running and crossing require dedicated temporal action verification.",
                "Clothing colours require a dedicated attribute verification stage.",
                "Internal emotions, personal identity and gender are not inferred."
            ]

        }

    except Exception as error:

        return {
            "success": False,
            "engine": ENGINE_NAME,
            "version": ENGINE_VERSION,
            "error": str(error),
            "objects": [],
            "relationships": [],
            "summary": {},
            "search_request": {},
            "limitations": [
                "Visual analysis failed. Check the model and input."
            ]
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
                    frame.get("video_name", "Unknown video")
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

            if not analysis.get("success"):
                continue

            results.append({

                "frame_index": index,

                "video": video_name,

                "timestamp": timestamp,

                "analysis": analysis

            })

        except Exception:
            continue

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
    
