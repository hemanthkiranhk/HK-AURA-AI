
# ============================================================
# HK AURA AI — VISUAL UNDERSTANDING ENGINE
# ONE VISION. ONE INTELLIGENCE.
# ============================================================

from typing import Any, Dict, List
import numpy as np
from PIL import Image

from object_detection import detect_objects
from relationship_analysis import analyze_relationships
from aura_intelligence import understand_search_request


def prepare_visual_input(image):
    """Convert supported images into OpenCV BGR format."""

    if image is None:
        return None

    if isinstance(image, Image.Image):
        return np.array(image.convert("RGB"))[:, :, ::-1].copy()

    if isinstance(image, np.ndarray):
        if image.size == 0:
            return None

        if len(image.shape) == 2:
            import cv2
            return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

        if image.shape[2] == 4:
            import cv2
            return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)

        return image.copy()

    return None


def detect_visual_objects(image, confidence=0.25):
    """Detect objects supported by the configured YOLO model."""

    try:
        detections = detect_objects(
            image,
            confidence=confidence
        )

        return detections if isinstance(detections, list) else []

    except Exception as error:
        return []


def build_visual_relationships(detections):
    """Calculate spatial relationships between detected objects."""

    try:
        return analyze_relationships(detections)
    except Exception:
        return []


def extract_visual_summary(image, detections):
    """Return basic image properties and detected labels."""

    height, width = image.shape[:2]

    labels = sorted({
        str(item.get("object", item.get("label", "unknown")))
        for item in detections
    })

    return {
        "image_width": int(width),
        "image_height": int(height),
        "detected_objects": labels,
        "object_count": len(detections),
        "orientation": (
            "landscape" if width > height
            else "portrait" if height > width
            else "square"
        )
    }


def analyze_visual_content(image, query=None):
    """
    Unified visual analysis.

    Reports model detections and spatial evidence.
    It does not treat proximity as proof of holding,
    carrying, identity, emotion or intention.
    """

    image = prepare_visual_input(image)

    if image is None:
        return {
            "success": False,
            "error": "Invalid or unsupported image",
            "objects": [],
            "relationships": [],
            "summary": {}
        }

    detections = detect_visual_objects(image)

    relationships = build_visual_relationships(
        detections
    )

    summary = extract_visual_summary(
        image,
        detections
    )

    search_request = (
        understand_search_request(query)
        if query else {}
    )

    return {
        "success": True,
        "objects": detections,
        "relationships": relationships,
        "summary": summary,
        "search_request": search_request,
        "limitations": [
            "Object detection is limited to supported model classes.",
            "Spatial proximity does not prove physical interaction.",
            "Actions and clothing attributes require separate verification.",
            "Internal emotions, identity and gender are not inferred."
        ]
    }


def analyze_video_frames(frames, query=None):
    """Analyse a collection of extracted video frames."""

    results = []

    for index, frame in enumerate(frames):

        image = frame

        if isinstance(frame, dict):
            image = (
                frame.get("image")
                or frame.get("frame")
                or frame.get("img")
            )

        analysis = analyze_visual_content(
            image,
            query=query
        )

        if analysis["success"]:
            results.append({
                "frame_index": index,
                "analysis": analysis
            })

    return results
