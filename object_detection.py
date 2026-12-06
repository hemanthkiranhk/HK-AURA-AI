
import cv2
import numpy as np
from ultralytics import YOLO
from functools import lru_cache


# ==========================================
# HK AURA AI - OBJECT DETECTION ENGINE
# ==========================================

MODEL_NAME = "yolo11n.pt"


@lru_cache(maxsize=1)
def load_model():
    """
    Load and reuse the YOLO11 Nano model.
    The model downloads automatically on first use.
    """
    return YOLO(MODEL_NAME)


def detect_objects(frame, confidence=0.25):
    """
    Detect general objects in an image frame.

    Returns:
        List of dictionaries containing:
        object, confidence, box
    """

    if frame is None:
        return []

    if not isinstance(frame, np.ndarray):
        return []

    if frame.size == 0:
        return []

    model = load_model()

    results = model.predict(
        source=frame,
        conf=float(confidence),
        verbose=False,
        device="cpu"
    )

    detections = []

    for result in results:
        if result.boxes is None:
            continue

        for box in result.boxes:
            class_id = int(box.cls[0].item())
            score = float(box.conf[0].item())

            object_name = model.names.get(
                class_id,
                str(class_id)
            )

            coordinates = box.xyxy[0].tolist()

            detections.append({
                "object": object_name,
                "confidence": round(score, 4),
                "box": [
                    round(float(value), 2)
                    for value in coordinates
                ]
            })

    return detections
    
