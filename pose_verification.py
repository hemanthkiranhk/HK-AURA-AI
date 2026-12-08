
# ============================================================
# HK HYPERTECH — AURA AI
# ADVANCED HUMAN POSE ANALYSIS ENGINE
# VERSION 6.0
# ============================================================

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import cv2
import numpy as np
import mediapipe as mp

from PIL import Image


ENGINE_NAME = "AURA Human Pose Analysis"
ENGINE_VERSION = "6.0"

MODEL_COMPLEXITY = 1
MIN_DETECTION_CONFIDENCE = 0.60
MIN_TRACKING_CONFIDENCE = 0.60
MIN_LANDMARK_VISIBILITY = 0.55

STANDING_KNEE_ANGLE = 150.0
MAX_TORSO_DEVIATION = 35.0

LOGGER = logging.getLogger("AURA.PoseVerification")


# ============================================================
# IMAGE PREPARATION
# ============================================================

def prepare_pose_image(image: Any) -> Optional[np.ndarray]:
    """Convert supported images into contiguous BGR uint8 arrays."""

    if image is None:
        return None

    try:
        if isinstance(image, Image.Image):
            image = np.asarray(image.convert("RGB"))
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        if not isinstance(image, np.ndarray) or image.size == 0:
            return None

        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

        elif image.ndim == 3:
            if image.shape[2] == 1:
                image = cv2.cvtColor(
                    image[:, :, 0],
                    cv2.COLOR_GRAY2BGR
                )
            elif image.shape[2] == 4:
                image = cv2.cvtColor(
                    image,
                    cv2.COLOR_BGRA2BGR
                )
            elif image.shape[2] != 3:
                return None
        else:
            return None

        if image.dtype != np.uint8:
            if np.issubdtype(image.dtype, np.floating):
                finite = image[np.isfinite(image)]

                if finite.size == 0:
                    return None

                if finite.min() >= 0 and finite.max() <= 1:
                    image = image * 255.0

            image = np.nan_to_num(
                image,
                nan=0.0,
                posinf=255.0,
                neginf=0.0
            )

            image = np.clip(image, 0, 255).astype(np.uint8)

        if image.shape[0] == 0 or image.shape[1] == 0:
            return None

        return np.ascontiguousarray(image)

    except Exception:
        LOGGER.exception("Image preparation failed.")
        return None


# ============================================================
# GEOMETRY
# ============================================================

def calculate_angle(first: Any, middle: Any, last: Any) -> Optional[float]:
    """Calculate the angle at the middle landmark."""

    try:
        a = np.array([first.x, first.y], dtype=np.float64)
        b = np.array([middle.x, middle.y], dtype=np.float64)
        c = np.array([last.x, last.y], dtype=np.float64)

        vector_1 = a - b
        vector_2 = c - b

        norm_1 = np.linalg.norm(vector_1)
        norm_2 = np.linalg.norm(vector_2)

        if norm_1 < 1e-8 or norm_2 < 1e-8:
            return None

        cosine = np.dot(vector_1, vector_2) / (norm_1 * norm_2)
        cosine = np.clip(cosine, -1.0, 1.0)

        angle = float(np.degrees(np.arccos(cosine)))

        return angle if np.isfinite(angle) else None

    except Exception:
        return None


def calculate_visibility(landmarks: list) -> float:
    """Return minimum visibility of supplied landmarks."""

    if not landmarks:
        return 0.0

    try:
        values = [
            float(point.visibility)
            for point in landmarks
        ]

        if not all(np.isfinite(value) for value in values):
            return 0.0

        return float(np.clip(min(values), 0.0, 1.0))

    except Exception:
        return 0.0


# ============================================================
# POSE VERIFIER
# ============================================================

class PoseVerifier:
    """
    Single-frame human posture analysis.

    Does not identify people or classify temporal actions.
    """

    def __init__(
        self,
        model_complexity: int = MODEL_COMPLEXITY,
        min_detection_confidence: float = MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence: float = MIN_TRACKING_CONFIDENCE
    ):

        model_complexity = int(model_complexity)
        min_detection_confidence = float(min_detection_confidence)
        min_tracking_confidence = float(min_tracking_confidence)

        if model_complexity not in (0, 1, 2):
            raise ValueError("Model complexity must be 0, 1 or 2.")

        if not (
            0.0 <= min_detection_confidence <= 1.0
            and 0.0 <= min_tracking_confidence <= 1.0
        ):
            raise ValueError("Confidence values must be between 0 and 1.")

        self.mp_pose = mp.solutions.pose
        self.pose = None
        self.closed = False

        try:
            self.pose = self.mp_pose.Pose(
                static_image_mode=True,
                model_complexity=model_complexity,
                enable_segmentation=False,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence
            )

        except Exception:
            LOGGER.exception("Pose model initialization failed.")
            self.closed = True
            raise

    def prepare_image(self, image: Any) -> Optional[np.ndarray]:
        return prepare_pose_image(image)

    @staticmethod
    def failure(reason: str, **extra) -> Dict[str, Any]:
        return {
            "success": False,
            "verified": False,
            "posture": "unknown",
            "reason": reason,
            "engine": ENGINE_NAME,
            "version": ENGINE_VERSION,
            **extra
        }

    # --------------------------------------------------------
    # MAIN ANALYSIS
    # --------------------------------------------------------

    def analyze_pose(self, image: Any) -> Dict[str, Any]:

        if self.closed or self.pose is None:
            return self.failure("Pose verifier is closed or unavailable.")

        image = self.prepare_image(image)

        if image is None:
            return self.failure("Invalid or unsupported image.")

        try:
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False

            result = self.pose.process(rgb)

            if not result.pose_landmarks:
                return self.failure("Human pose landmarks were not detected.")

            landmarks = result.pose_landmarks.landmark
            pose = self.mp_pose.PoseLandmark

            def landmark(name: str):
                return landmarks[getattr(pose, name).value]

            points = {
                "left_shoulder": landmark("LEFT_SHOULDER"),
                "right_shoulder": landmark("RIGHT_SHOULDER"),
                "left_hip": landmark("LEFT_HIP"),
                "right_hip": landmark("RIGHT_HIP"),
                "left_knee": landmark("LEFT_KNEE"),
                "right_knee": landmark("RIGHT_KNEE"),
                "left_ankle": landmark("LEFT_ANKLE"),
                "right_ankle": landmark("RIGHT_ANKLE")
            }

            left_leg = [
                points["left_hip"],
                points["left_knee"],
                points["left_ankle"]
            ]

            right_leg = [
                points["right_hip"],
                points["right_knee"],
                points["right_ankle"]
            ]

            left_visibility = calculate_visibility(left_leg)
            right_visibility = calculate_visibility(right_leg)

            valid_left = left_visibility >= MIN_LANDMARK_VISIBILITY
            valid_right = right_visibility >= MIN_LANDMARK_VISIBILITY

            if not valid_left and not valid_right:
                return self.failure(
                    "Leg landmarks are not sufficiently visible.",
                    left_visibility=round(left_visibility, 3),
                    right_visibility=round(right_visibility, 3)
                )

            left_angle = (
                calculate_angle(*left_leg)
                if valid_left else None
            )

            right_angle = (
                calculate_angle(*right_leg)
                if valid_right else None
            )

            knee_angles = [
                value for value in (left_angle, right_angle)
                if value is not None
            ]

            if not knee_angles:
                return self.failure("Unable to calculate knee angles.")

            average_knee_angle = float(np.mean(knee_angles))

            shoulder_visibility = calculate_visibility([
                points["left_shoulder"],
                points["right_shoulder"]
            ])

            hip_visibility = calculate_visibility([
                points["left_hip"],
                points["right_hip"]
            ])

            torso_angle = None

            if (
                shoulder_visibility >= MIN_LANDMARK_VISIBILITY
                and hip_visibility >= MIN_LANDMARK_VISIBILITY
            ):
                shoulder_x = (
                    points["left_shoulder"].x
                    + points["right_shoulder"].x
                ) / 2.0

                shoulder_y = (
                    points["left_shoulder"].y
                    + points["right_shoulder"].y
                ) / 2.0

                hip_x = (
                    points["left_hip"].x
                    + points["right_hip"].x
                ) / 2.0

                hip_y = (
                    points["left_hip"].y
                    + points["right_hip"].y
                ) / 2.0

                dx = shoulder_x - hip_x
                dy = shoulder_y - hip_y

                torso_angle = float(
                    np.degrees(np.arctan2(abs(dx), abs(dy)))
                )

            # Require torso landmarks as well as leg landmarks.
            if torso_angle is None:
                return self.failure(
                    "Torso landmarks are not sufficiently visible.",
                    left_visibility=round(left_visibility, 3),
                    right_visibility=round(right_visibility, 3)
                )

            knee_extended = average_knee_angle >= STANDING_KNEE_ANGLE
            torso_upright = torso_angle <= MAX_TORSO_DEVIATION

            standing_like = knee_extended and torso_upright

            reason = (
                "Standing-like posture supported by landmark geometry."
                if standing_like
                else "Standing-like posture was not established."
            )

            visible_scores = [
                left_visibility if valid_left else None,
                right_visibility if valid_right else None,
                shoulder_visibility,
                hip_visibility
            ]

            visible_scores = [
                value for value in visible_scores if value is not None
            ]

            overall_visibility = float(np.mean(visible_scores))

            return {
                "success": True,
                "verified": bool(standing_like),
                "reason": reason,
                "engine": ENGINE_NAME,
                "version": ENGINE_VERSION,
                "posture": (
                    "standing_like" if standing_like else "not_confirmed"
                ),
                "visibility": round(overall_visibility, 3),
                "left_visibility": round(left_visibility, 3),
                "right_visibility": round(right_visibility, 3),
                "left_knee_angle": (
                    round(left_angle, 2) if left_angle is not None else None
                ),
                "right_knee_angle": (
                    round(right_angle, 2) if right_angle is not None else None
                ),
                "average_knee_angle": round(average_knee_angle, 2),
                "torso_angle": round(torso_angle, 2),
                "checks": {
                    "knee_extension": bool(knee_extended),
                    "torso_upright": bool(torso_upright),
                    "left_leg_visible": bool(valid_left),
                    "right_leg_visible": bool(valid_right)
                },
                "limitations": [
                    "Single-frame posture estimation only",
                    "Not a temporal action-recognition model",
                    "Camera angle and occlusion may affect accuracy",
                    "Standing-like geometry is not proof of activity"
                ]
            }

        except Exception as error:
            LOGGER.exception("Pose analysis failed.")
            return self.failure(f"Pose analysis error: {error}")

    # --------------------------------------------------------
    # BACKWARD COMPATIBILITY
    # --------------------------------------------------------

    def verify_standing(self, image: Any) -> Dict[str, Any]:
        return self.analyze_pose(image)

    # --------------------------------------------------------
    # CLEANUP
    # --------------------------------------------------------

    def close(self):

        if self.closed:
            return

        try:
            if self.pose is not None:
                self.pose.close()

        except Exception:
            LOGGER.exception("Pose cleanup failed.")

        finally:
            self.pose = None
            self.closed = True

    def __enter__(self):
        if self.closed:
            raise RuntimeError("Pose verifier is closed.")
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        return False


# ============================================================
# ENGINE DIAGNOSTICS
# ============================================================

def pose_engine_status() -> Dict[str, Any]:

    return {
        "success": True,
        "engine": ENGINE_NAME,
        "version": ENGINE_VERSION,
        "model": "MediaPipe Pose",
        "model_complexity": MODEL_COMPLEXITY,
        "static_image_mode": True,
        "minimum_landmark_visibility": MIN_LANDMARK_VISIBILITY,
        "standing_knee_angle": STANDING_KNEE_ANGLE,
        "maximum_torso_deviation": MAX_TORSO_DEVIATION,
        "capabilities": [
            "Human pose landmark detection",
            "Landmark visibility analysis",
            "Knee-angle estimation",
            "Torso orientation estimation",
            "Standing-like posture assessment"
        ],
        "limitations": [
            "No temporal walking recognition",
            "No running recognition",
            "No crossing-street recognition",
            "No identity recognition"
        ]
    }


# ============================================================
# END OF AURA HUMAN POSE ANALYSIS ENGINE V6.0
# ============================================================
