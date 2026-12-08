
# ============================================================
# HK HYPERTECH — AURA AI
# ADVANCED OBJECT DETECTION ENGINE
# VERSION 5.0
# ============================================================

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any, Dict, List, Optional, Union

import cv2
import numpy as np
import torch

from ultralytics import YOLO


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_NAME = "yolo11n.pt"

DEFAULT_CONFIDENCE = 0.25
DEFAULT_IOU = 0.45
DEFAULT_IMAGE_SIZE = 640
DEFAULT_MAX_DETECTIONS = 300

ENGINE_NAME = "AURA YOLO Object Detection"
ENGINE_VERSION = "5.0"

LOGGER = logging.getLogger("AURA.ObjectDetection")


# ============================================================
# DEVICE MANAGEMENT
# ============================================================

def get_inference_device() -> str:
    """
    Select an available inference device.

    CUDA is preferred when available.
    CPU is used as a reliable fallback.
    """

    try:
        if torch.cuda.is_available():
            return "0"
    except Exception:
        pass

    return "cpu"


# ============================================================
# MODEL LOADING
# ============================================================

@lru_cache(maxsize=2)
def load_model(
    model_name: str = MODEL_NAME
) -> YOLO:
    """
    Load and cache a YOLO model.

    The first model load may download weights.
    """

    model_name = str(model_name).strip()

    if not model_name:
        raise ValueError("A valid YOLO model name is required.")

    model = YOLO(model_name)

    return model


# ============================================================
# IMAGE VALIDATION AND PREPARATION
# ============================================================

def prepare_detection_image(
    frame: Any
) -> Optional[np.ndarray]:
    """
    Validate and normalize an image for YOLO.

    Supported:
        - OpenCV BGR images
        - RGB NumPy arrays are not distinguishable automatically;
          NumPy input is treated as OpenCV BGR.
        - Grayscale arrays
        - BGRA arrays

    Returns:
        Contiguous uint8 BGR image or None.
    """

    if frame is None:
        return None

    if not isinstance(frame, np.ndarray):
        return None

    try:

        if frame.size == 0:
            return None

        image = frame

        if image.ndim == 2:

            image = cv2.cvtColor(
                image,
                cv2.COLOR_GRAY2BGR
            )

        elif image.ndim == 3:

            channels = image.shape[2]

            if channels == 1:

                image = cv2.cvtColor(
                    image[:, :, 0],
                    cv2.COLOR_GRAY2BGR
                )

            elif channels == 4:

                image = cv2.cvtColor(
                    image,
                    cv2.COLOR_BGRA2BGR
                )

            elif channels != 3:

                return None

        else:

            return None

        if image.dtype != np.uint8:

            if np.issubdtype(image.dtype, np.floating):

                finite_values = image[
                    np.isfinite(image)
                ]

                if finite_values.size == 0:
                    return None

                if finite_values.max() <= 1.0:
                    image = image * 255.0

            image = np.nan_to_num(
                image,
                nan=0.0,
                posinf=255.0,
                neginf=0.0
            )

            image = np.clip(
                image,
                0,
                255
            ).astype(np.uint8)

        if image.shape[0] <= 0 or image.shape[1] <= 0:
            return None

        return np.ascontiguousarray(image)

    except Exception as error:

        LOGGER.warning(
            "Image preparation failed: %s",
            error
        )

        return None


# ============================================================
# DETECTION VALIDATION
# ============================================================

def validate_detection_settings(
    confidence: float,
    iou: float,
    image_size: int,
    max_detections: int
) -> Optional[Dict[str, Any]]:
    """Validate inference parameters."""

    try:

        confidence = float(confidence)
        iou = float(iou)

        image_size = int(image_size)
        max_detections = int(max_detections)

        if not 0.0 <= confidence <= 1.0:
            return None

        if not 0.0 <= iou <= 1.0:
            return None

        if image_size < 32:
            return None

        if max_detections < 1:
            return None

        return {
            "confidence": confidence,
            "iou": iou,
            "image_size": image_size,
            "max_detections": max_detections
        }

    except (TypeError, ValueError, OverflowError):

        return None


# ============================================================
# CLASS NAME RESOLUTION
# ============================================================

def get_class_name(
    model: YOLO,
    class_id: int
) -> str:
    """Resolve a class ID into its readable label."""

    names = model.names

    if isinstance(names, dict):

        return str(
            names.get(class_id, class_id)
        )

    if isinstance(names, (list, tuple)):

        if 0 <= class_id < len(names):
            return str(names[class_id])

    return str(class_id)


# ============================================================
# BOX PROCESSING
# ============================================================

def normalize_box(
    coordinates: Any,
    image_width: int,
    image_height: int
) -> Optional[Dict[str, Any]]:
    """
    Validate bounding-box coordinates.

    Coordinates use:
        x1, y1, x2, y2

    Values are clipped to image boundaries.
    """

    try:

        values = np.asarray(
            coordinates,
            dtype=np.float32
        ).reshape(-1)

        if len(values) != 4:
            return None

        if not np.all(np.isfinite(values)):
            return None

        x1, y1, x2, y2 = values.tolist()

        x1 = float(np.clip(x1, 0, image_width))
        y1 = float(np.clip(y1, 0, image_height))

        x2 = float(np.clip(x2, 0, image_width))
        y2 = float(np.clip(y2, 0, image_height))

        if x2 <= x1 or y2 <= y1:
            return None

        width = x2 - x1
        height = y2 - y1

        center_x = (x1 + x2) / 2.0
        center_y = (y1 + y2) / 2.0

        return {

            "box": [
                round(x1, 2),
                round(y1, 2),
                round(x2, 2),
                round(y2, 2)
            ],

            "center": [
                round(center_x, 2),
                round(center_y, 2)
            ],

            "width": round(width, 2),

            "height": round(height, 2),

            "area": round(width * height, 2)

        }

    except Exception:
        return None


# ============================================================
# RESULT EXTRACTION
# ============================================================

def extract_detections(
    results: Any,
    model: YOLO,
    image_width: int,
    image_height: int
) -> List[Dict[str, Any]]:
    """
    Convert Ultralytics results into AURA's
    standardized detection format.
    """

    detections = []

    if results is None:
        return detections

    for result in results:

        boxes = getattr(
            result,
            "boxes",
            None
        )

        if boxes is None:
            continue

        for detection in boxes:

            try:

                class_id = int(
                    detection.cls[0].item()
                )

                score = float(
                    detection.conf[0].item()
                )

                if not np.isfinite(score):
                    continue

                coordinates = (
                    detection.xyxy[0].detach().cpu().numpy()
                )

                box_info = normalize_box(
                    coordinates,
                    image_width,
                    image_height
                )

                if box_info is None:
                    continue

                object_name = get_class_name(
                    model,
                    class_id
                )

                detections.append({

                    # Backward-compatible fields.
                    "object": object_name,

                    "confidence": round(score, 4),

                    "box": box_info["box"],

                    # Additional structured information.
                    "class_id": class_id,

                    "center": box_info["center"],

                    "width": box_info["width"],

                    "height": box_info["height"],

                    "area": box_info["area"],

                    "detection_engine": ENGINE_NAME,

                    "detection_version": ENGINE_VERSION

                })

            except Exception as error:

                LOGGER.debug(
                    "Individual detection skipped: %s",
                    error
                )

                continue

    return detections


# ============================================================
# MAIN OBJECT DETECTION
# ============================================================

def detect_objects(
    frame: Any,
    confidence: float = DEFAULT_CONFIDENCE,
    iou: float = DEFAULT_IOU,
    image_size: int = DEFAULT_IMAGE_SIZE,
    max_detections: int = DEFAULT_MAX_DETECTIONS,
    classes: Optional[List[int]] = None,
    device: Optional[str] = None
) -> List[Dict[str, Any]]:
    """
    Detect objects in an image frame.

    Existing interface remains compatible:

        detect_objects(frame, confidence=0.25)

    Optional controls:
        confidence
        iou
        image_size
        max_detections
        classes
        device

    Returns:
        List of dictionaries containing:

        object
        confidence
        box
        class_id
        center
        width
        height
        area

    Important:
        Object detection identifies visible object categories.
        It does not independently verify actions or identity.
    """

    # --------------------------------------------------------
    # PREPARE IMAGE
    # --------------------------------------------------------

    image = prepare_detection_image(frame)

    if image is None:
        return []

    image_height, image_width = image.shape[:2]

    # --------------------------------------------------------
    # VALIDATE SETTINGS
    # --------------------------------------------------------

    settings = validate_detection_settings(
        confidence,
        iou,
        image_size,
        max_detections
    )

    if settings is None:

        LOGGER.warning(
            "Invalid object detection settings."
        )

        return []

    # --------------------------------------------------------
    # VALIDATE CLASS FILTER
    # --------------------------------------------------------

    if classes is not None:

        if not isinstance(classes, (list, tuple)):
            return []

        try:

            classes = [
                int(class_id)
                for class_id in classes
            ]

        except (TypeError, ValueError):
            return []

    # --------------------------------------------------------
    # DEVICE SELECTION
    # --------------------------------------------------------

    selected_device = (
        str(device)
        if device is not None
        else get_inference_device()
    )

    # --------------------------------------------------------
    # LOAD MODEL
    # --------------------------------------------------------

    try:

        model = load_model(MODEL_NAME)

    except Exception as error:

        LOGGER.error(
            "YOLO model loading failed: %s",
            error
        )

        return []

    # --------------------------------------------------------
    # MODEL INFERENCE
    # --------------------------------------------------------

    try:

        results = model.predict(

            source=image,

            conf=settings["confidence"],

            iou=settings["iou"],

            imgsz=settings["image_size"],

            max_det=settings["max_detections"],

            classes=classes,

            verbose=False,

            device=selected_device

        )

    except Exception as error:

        LOGGER.warning(
            "YOLO inference failed on device %s: %s",
            selected_device,
            error
        )

        # Attempt CPU recovery if GPU inference fails.
        if selected_device != "cpu":

            try:

                results = model.predict(

                    source=image,

                    conf=settings["confidence"],

                    iou=settings["iou"],

                    imgsz=settings["image_size"],

                    max_det=settings["max_detections"],

                    classes=classes,

                    verbose=False,

                    device="cpu"

                )

            except Exception as fallback_error:

                LOGGER.error(
                    "CPU inference recovery failed: %s",
                    fallback_error
                )

                return []

        else:

            return []

    # --------------------------------------------------------
    # EXTRACT DETECTIONS
    # --------------------------------------------------------

    return extract_detections(
        results,
        model,
        image_width,
        image_height
    )


# ============================================================
# ENGINE DIAGNOSTICS
# ============================================================

def detection_engine_status() -> Dict[str, Any]:
    """Return object detection engine configuration."""

    return {

        "success": True,

        "engine": ENGINE_NAME,

        "version": ENGINE_VERSION,

        "model": MODEL_NAME,

        "device": get_inference_device(),

        "default_confidence": DEFAULT_CONFIDENCE,

        "default_iou": DEFAULT_IOU,

        "default_image_size": DEFAULT_IMAGE_SIZE,

        "maximum_detections": DEFAULT_MAX_DETECTIONS,

        "supported_formats": [
            "NumPy BGR",
            "NumPy grayscale",
            "NumPy BGRA"
        ],

        "capabilities": [
            "Object detection",
            "Class classification",
            "Bounding boxes",
            "Object centers",
            "Bounding-box dimensions",
            "Detection confidence",
            "Class filtering"
        ],

        "limitations": [
            "No identity recognition",
            "No independent action recognition",
            "No temporal tracking in this module"
        ]

    }


# ============================================================
# END OF AURA OBJECT DETECTION ENGINE V5.0
# ============================================================
