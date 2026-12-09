
"""Conservative visual attribute analysis for HK AURA AI."""

from __future__ import annotations

from typing import Any
import numpy as np

try:
    import cv2
except Exception:
    cv2 = None


COLOR_RANGES = {
    "red": ((0, 70, 50), (10, 255, 255)),
    "orange": ((11, 70, 50), (24, 255, 255)),
    "yellow": ((25, 70, 50), (35, 255, 255)),
    "green": ((36, 45, 35), (85, 255, 255)),
    "blue": ((86, 45, 35), (130, 255, 255)),
    "purple": ((131, 35, 35), (160, 255, 255)),
    "pink": ((150, 25, 80), (179, 180, 255)),
    "white": ((0, 0, 190), (179, 45, 255)),
    "gray": ((0, 0, 65), (179, 45, 189)),
    "black": ((0, 0, 0), (179, 255, 64)),
    "brown": ((5, 45, 25), (25, 220, 170)),
}


def _valid_box(box, width: int, height: int):

    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None

    try:
        x1, y1, x2, y2 = [
            int(round(float(value)))
            for value in box
        ]
    except (TypeError, ValueError):
        return None

    x1 = max(0, min(x1, width))
    x2 = max(0, min(x2, width))
    y1 = max(0, min(y1, height))
    y2 = max(0, min(y2, height))

    if x2 <= x1 or y2 <= y1:
        return None

    return x1, y1, x2, y2


def estimate_region_color(image: Any, box=None):

    if cv2 is None:
        return {
            "available": False,
            "color": None,
            "confidence": 0.0,
            "reason": "OpenCV is unavailable.",
        }

    if image is None:
        return {
            "available": False,
            "color": None,
            "confidence": 0.0,
            "reason": "No image supplied.",
        }

    arr = np.asarray(image)

    if arr.ndim != 3 or arr.shape[2] not in (3, 4):
        return {
            "available": False,
            "color": None,
            "confidence": 0.0,
            "reason": "Expected a colour image.",
        }

    if arr.shape[2] == 4:
        arr = arr[:, :, :3]

    height, width = arr.shape[:2]

    if box is not None:

        valid = _valid_box(box, width, height)

        if valid is None:
            return {
                "available": False,
                "color": None,
                "confidence": 0.0,
                "reason": "Invalid crop coordinates.",
            }

        x1, y1, x2, y2 = valid

        crop_height = y2 - y1

        y_start = y1 + int(crop_height * 0.20)
        y_end = y1 + int(crop_height * 0.72)

        arr = arr[
            y_start:max(y_start + 1, y_end),
            x1:x2
        ]

    if arr.size == 0:
        return {
            "available": False,
            "color": None,
            "confidence": 0.0,
            "reason": "Image crop is empty.",
        }

    # Project image convention: OpenCV BGR.
    hsv = cv2.cvtColor(
        arr.astype(np.uint8),
        cv2.COLOR_BGR2HSV
    )

    counts = {}

    for name, (low, high) in COLOR_RANGES.items():

        mask = cv2.inRange(
            hsv,
            np.array(low, dtype=np.uint8),
            np.array(high, dtype=np.uint8)
        )

        counts[name] = int(np.count_nonzero(mask))

    total = max(1, hsv.shape[0] * hsv.shape[1])

    color, count = max(
        counts.items(),
        key=lambda item: item[1]
    )

    share = count / total

    if share < 0.12:
        return {
            "available": True,
            "color": None,
            "confidence": 0.0,
            "coverage": round(share, 4),
            "reason": "No dominant colour is sufficiently clear.",
        }

    return {
        "available": True,
        "color": color,
        "confidence": round(min(0.85, share), 3),
        "coverage": round(share, 4),
        "reason": (
            "Heuristic dominant-colour estimate; "
            "not clothing classification."
        ),
    }


def analyze_attributes(
    image: Any,
    person_box=None,
    detector_attributes=None
):

    detector_attributes = detector_attributes or []

    color = estimate_region_color(
        image,
        person_box
    )

    return {
        "success": bool(color.get("available")),
        "color_estimate": color,
        "detector_attributes": list(detector_attributes),
        "accessories": {
            "verified": [],
            "unsupported": [
                "glasses",
                "sunglasses",
                "hat",
                "jewellery",
            ],
        },
        "limitations": [
            "Colour estimates may be affected by lighting.",
            "A torso crop does not prove garment identity.",
            "Accessories require a suitable trained detector.",
        ],
    }

def attribute_engine_status():

    return {
        "module": "attribute_analysis",
        "opencv_available": cv2 is not None,
        "color_estimation": cv2 is not None,
        "trained_clothing_classifier": False,
        "accessory_recognition": False,
        "status": "available_with_limitations",
        "limitations": [
            "Dominant color is an estimate.",
            "Clothing type is not independently verified.",
            "Accessory recognition is not implemented."
        ]
    }

