
# ============================================================
# HK AURA AI — VISUAL UNDERSTANDING ENGINE
# VERSION 2.0
# ONE VISION. ONE INTELLIGENCE.
# ============================================================

from typing import Any, Dict, List

import numpy as np
import cv2

from PIL import Image

from object_detection import detect_objects
from relationship_analysis import analyze_relationships
from aura_intelligence import understand_search_request


# ============================================================
# IMAGE PREPARATION
# ============================================================

def prepare_visual_input(image):

    if image is None:
        return None

    if isinstance(image, Image.Image):
        rgb = np.array(image.convert("RGB"))
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    if isinstance(image, np.ndarray):

        if image.size == 0:
            return None

        if len(image.shape) == 2:
            return cv2.cvtColor(
                image,
                cv2.COLOR_GRAY2BGR
            )

        if len(image.shape) == 3:

            if image.shape[2] == 4:
                return cv2.cvtColor(
                    image,
                    cv2.COLOR_BGRA2BGR
                )

            if image.shape[2] == 3:
                return image.copy()

    return None


# ============================================================
# OBJECT DETECTION
# ============================================================

def detect_visual_objects(image, confidence=0.25):

    try:

        detections = detect_objects(
            image,
            confidence=confidence
        )

        if isinstance(detections, list):
            return detections

        return []

    except Exception:
        return []


# ============================================================
# SPATIAL RELATIONSHIP ANALYSIS
# ============================================================

def build_visual_relationships(detections):

    try:
        return analyze_relationships(detections)

    except Exception:
        return []


# ============================================================
# VISUAL SUMMARY
# ============================================================

def extract_visual_summary(image, detections):

    height, width = image.shape[:2]

    labels = sorted({
        str(
            item.get(
                "object",
                item.get("label", "unknown")
            )
        )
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


# ============================================================
# MAIN VISUAL UNDERSTANDING FUNCTION
# ============================================================

def analyze_visual_content(image, query=None):

    image = prepare_visual_input(image)

    if image is None:

        return {
            "success": False,
            "error": "Invalid or unsupported image",
            "objects": [],
            "relationships": [],
            "summary": {},
            "limitations": []
        }

    detections = detect_visual_objects(image)

    relationships = build_visual_relationships(
        detections
    )

    summary = extract_visual_summary(
        image,
        detections
    )

    search_request = {}

    if query:

        try:
            search_request = understand_search_request(
                query
            )

        except Exception:
            search_request = {}

    return {
        "success": True,
        "objects": detections,
        "relationships": relationships,
        "summary": summary,
        "search_request": search_request,
        "limitations": [
            "Object detection is limited to supported model classes.",
            "Spatial proximity does not prove physical interaction.",
            "Actions and clothing attributes need separate verification.",
            "Internal emotions, identity and gender are not inferred."
        ]
    }


# ============================================================
# VIDEO FRAME ANALYSIS
# ============================================================

def analyze_video_frames(frames, query=None):

    results = []

    for index, frame in enumerate(frames):

        image = frame

        if isinstance(frame, dict):

            image = frame.get("image")

            if image is None:
                image = frame.get("frame")

            if image is None:
                image = frame.get("img")

        if image is None:
            continue

        analysis = analyze_visual_content(
            image,
            query=query
        )

        if analysis.get("success"):

            results.append({
                "frame_index": index,
                "analysis": analysis
            })

    return results


# ============================================================
# MODULE HEALTH CHECK
# ============================================================

def visual_engine_status():

    return {
        "engine": "HK AURA AI Visual Understanding Engine",
        "version": "2.0",
        "object_detection": callable(detect_objects),
        "relationship_analysis": callable(analyze_relationships),
        "query_understanding": callable(
            understand_search_request
        ),
        "status": "ready"
    }
    
