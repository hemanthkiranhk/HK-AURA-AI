
# ============================================================
# HK HYPERTECH — AURA AI
# ADVANCED HUMAN POSE & TEMPORAL MOVEMENT ENGINE
# VERSION 7.0
# ONE VISION. ONE INTELLIGENCE.
# ============================================================

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence

import cv2
import numpy as np
import mediapipe as mp

from PIL import Image


ENGINE_NAME = "AURA Human Pose & Temporal Intelligence"
ENGINE_VERSION = "7.0"

MODEL_COMPLEXITY = 1
MIN_DETECTION_CONFIDENCE = 0.60
MIN_TRACKING_CONFIDENCE = 0.60
MIN_LANDMARK_VISIBILITY = 0.55

LOGGER = logging.getLogger("AURA.PoseVerification")

# Landmark indices are MediaPipe Pose indices.
LANDMARK_NAMES = {
    0: "nose",
    11: "left_shoulder",
    12: "right_shoulder",
    13: "left_elbow",
    14: "right_elbow",
    15: "left_wrist",
    16: "right_wrist",
    23: "left_hip",
    24: "right_hip",
    25: "left_knee",
    26: "right_knee",
    27: "left_ankle",
    28: "right_ankle",
    29: "left_heel",
    30: "right_heel",
    31: "left_foot",
    32: "right_foot",
}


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

            image = np.clip(
                image, 0, 255
            ).astype(np.uint8)

        if image.shape[0] == 0 or image.shape[1] == 0:
            return None

        return np.ascontiguousarray(image)

    except Exception:
        LOGGER.exception("Image preparation failed.")
        return None


# ============================================================
# GEOMETRY
# ============================================================

def calculate_angle(
    first: Any,
    middle: Any,
    last: Any
) -> Optional[float]:
    """Calculate angle at the middle landmark."""

    try:
        a = np.array(
            [first.x, first.y],
            dtype=np.float64
        )
        b = np.array(
            [middle.x, middle.y],
            dtype=np.float64
        )
        c = np.array(
            [last.x, last.y],
            dtype=np.float64
        )

        vector_1 = a - b
        vector_2 = c - b

        norm_1 = np.linalg.norm(vector_1)
        norm_2 = np.linalg.norm(vector_2)

        if norm_1 < 1e-8 or norm_2 < 1e-8:
            return None

        cosine = np.dot(
            vector_1, vector_2
        ) / (norm_1 * norm_2)

        cosine = np.clip(cosine, -1.0, 1.0)

        angle = float(
            np.degrees(np.arccos(cosine))
        )

        return angle if np.isfinite(angle) else None

    except Exception:
        return None


def calculate_visibility(landmarks: list) -> float:

    if not landmarks:
        return 0.0

    try:
        values = [
            float(point.visibility)
            for point in landmarks
        ]

        if not all(np.isfinite(value) for value in values):
            return 0.0

        return float(
            np.clip(min(values), 0.0, 1.0)
        )

    except Exception:
        return 0.0


def point_distance(first, second) -> float:

    return float(
        np.linalg.norm(
            np.array(first, dtype=float)
            - np.array(second, dtype=float)
        )
    )


def safe_mean(values) -> Optional[float]:

    valid = [
        float(value)
        for value in values
        if value is not None and np.isfinite(value)
    ]

    return float(np.mean(valid)) if valid else None


# ============================================================
# POSE VERIFIER
# ============================================================

class PoseVerifier:
    """
    Single-frame pose and posture analysis.

    Temporal activities are handled separately by
    analyze_sequence() and PoseSequenceAnalyzer.
    """

    def __init__(
        self,
        model_complexity: int = MODEL_COMPLEXITY,
        min_detection_confidence: float = MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence: float = MIN_TRACKING_CONFIDENCE
    ):

        model_complexity = int(model_complexity)
        min_detection_confidence = float(
            min_detection_confidence
        )
        min_tracking_confidence = float(
            min_tracking_confidence
        )

        if model_complexity not in (0, 1, 2):
            raise ValueError(
                "Model complexity must be 0, 1 or 2."
            )

        if not (
            0 <= min_detection_confidence <= 1
            and 0 <= min_tracking_confidence <= 1
        ):
            raise ValueError(
                "Confidence values must be between 0 and 1."
            )

        self.mp_pose = mp.solutions.pose
        self.pose = None
        self.closed = False

        self.pose = self.mp_pose.Pose(
            static_image_mode=True,
            model_complexity=model_complexity,
            enable_segmentation=False,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )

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

    def prepare_image(self, image):
        return prepare_pose_image(image)

    # --------------------------------------------------------
    # LANDMARK EXTRACTION
    # --------------------------------------------------------

    def extract_landmarks(self, image):

        if self.closed or self.pose is None:
            return None, "Pose verifier is unavailable."

        image = self.prepare_image(image)

        if image is None:
            return None, "Invalid or unsupported image."

        try:
            rgb = cv2.cvtColor(
                image, cv2.COLOR_BGR2RGB
            )

            rgb.flags.writeable = False

            result = self.pose.process(rgb)

            if not result.pose_landmarks:
                return None, "Human pose landmarks not detected."

            landmarks = result.pose_landmarks.landmark

            output = {}

            for index, name in LANDMARK_NAMES.items():

                point = landmarks[index]

                x = float(point.x)
                y = float(point.y)
                z = float(point.z)
                visibility = float(point.visibility)

                if not all(
                    np.isfinite(value)
                    for value in (x, y, z, visibility)
                ):
                    continue

                output[name] = {
                    "x": x,
                    "y": y,
                    "z": z,
                    "visibility": float(
                        np.clip(visibility, 0, 1)
                    )
                }

            return output, None

        except Exception as error:
            LOGGER.exception("Landmark extraction failed.")
            return None, str(error)

    # --------------------------------------------------------
    # LANDMARK HELPERS
    # --------------------------------------------------------

    @staticmethod
    def point(landmarks, name):

        item = landmarks.get(name)

        if not item:
            return None

        if item["visibility"] < MIN_LANDMARK_VISIBILITY:
            return None

        return item

    @staticmethod
    def midpoint(first, second):

        if first is None or second is None:
            return None

        return {
            "x": (first["x"] + second["x"]) / 2,
            "y": (first["y"] + second["y"]) / 2,
            "z": (first["z"] + second["z"]) / 2
        }

    @staticmethod
    def angle_from_points(first, middle, last):

        if first is None or middle is None or last is None:
            return None

        a = type(
            "Point", (), first
        )()

        b = type(
            "Point", (), middle
        )()

        c = type(
            "Point", (), last
        )()

        return calculate_angle(a, b, c)

    # --------------------------------------------------------
    # POSTURE CLASSIFICATION
    # --------------------------------------------------------

    def classify_posture(self, landmarks):

        left_shoulder = self.point(
            landmarks, "left_shoulder"
        )
        right_shoulder = self.point(
            landmarks, "right_shoulder"
        )

        left_hip = self.point(
            landmarks, "left_hip"
        )
        right_hip = self.point(
            landmarks, "right_hip"
        )

        left_knee = self.point(
            landmarks, "left_knee"
        )
        right_knee = self.point(
            landmarks, "right_knee"
        )

        left_ankle = self.point(
            landmarks, "left_ankle"
        )
        right_ankle = self.point(
            landmarks, "right_ankle"
        )

        shoulder = self.midpoint(
            left_shoulder, right_shoulder
        )
        hip = self.midpoint(
            left_hip, right_hip
        )

        if shoulder is None or hip is None:
            return {
                "posture": "unknown",
                "verified": False,
                "reason": "Insufficient torso visibility.",
                "angles": {}
            }

        left_knee_angle = self.angle_from_points(
            left_hip, left_knee, left_ankle
        )

        right_knee_angle = self.angle_from_points(
            right_hip, right_knee, right_ankle
        )

        knee_angle = safe_mean([
            left_knee_angle,
            right_knee_angle
        ])

        torso_dx = shoulder["x"] - hip["x"]
        torso_dy = shoulder["y"] - hip["y"]

        torso_angle = float(
            np.degrees(
                np.arctan2(
                    abs(torso_dx),
                    abs(torso_dy) + 1e-8
                )
            )
        )

        torso_horizontal = (
            abs(torso_dx) > abs(torso_dy)
        )

        hip_knee_vertical = None

        if left_knee is not None:
            hip_knee_vertical = abs(
                hip["y"] - left_knee["y"]
            )

        if right_knee is not None:
            value = abs(
                hip["y"] - right_knee["y"]
            )

            hip_knee_vertical = (
                value if hip_knee_vertical is None
                else (hip_knee_vertical + value) / 2
            )

        ankle_visibility = safe_mean([
            landmarks.get("left_ankle", {}).get("visibility"),
            landmarks.get("right_ankle", {}).get("visibility")
        ])

        # Lying-like: torso orientation is close to horizontal.
        if torso_horizontal:

            posture = "lying_like"

        # Sitting-like: knees are bent and hips are relatively
        # low compared with the shoulder position.
        elif (
            knee_angle is not None
            and knee_angle < 125
            and hip["y"] > shoulder["y"]
        ):

            posture = "sitting_like"

        # Deep knee flexion with low hip position.
        elif (
            knee_angle is not None
            and knee_angle < 115
            and hip_knee_vertical is not None
            and hip_knee_vertical < 0.18
        ):

            posture = "squatting_like"

        # Kneeling-like: knees are relatively close to the
        # hip level and visible ankle/knee geometry is limited.
        elif (
            knee_angle is not None
            and knee_angle < 135
            and hip_knee_vertical is not None
            and hip_knee_vertical < 0.12
        ):

            posture = "kneeling_like"

        # Bending-like: torso leans forward significantly.
        elif torso_angle > 35:

            posture = "bending_like"

        elif (
            knee_angle is not None
            and knee_angle >= 150
            and torso_angle <= 35
        ):

            posture = "standing_like"

        else:

            posture = "uncertain"

        return {
            "posture": posture,
            "verified": posture != "uncertain",
            "reason": (
                "Posture estimated from visible landmark geometry."
            ),
            "angles": {
                "left_knee": left_knee_angle,
                "right_knee": right_knee_angle,
                "average_knee": knee_angle,
                "torso": torso_angle
            },
            "visibility": {
                "shoulders": calculate_visibility([
                    type("Point", (), left_shoulder)()
                    if left_shoulder else None,
                    type("Point", (), right_shoulder)()
                    if right_shoulder else None
                ]) if left_shoulder and right_shoulder else 0.0,
                "ankles": ankle_visibility
            }
        }

    # --------------------------------------------------------
    # UPPER BODY OBSERVATIONS
    # --------------------------------------------------------

    def analyze_upper_body(self, landmarks):

        left_shoulder = self.point(
            landmarks, "left_shoulder"
        )
        right_shoulder = self.point(
            landmarks, "right_shoulder"
        )

        left_wrist = self.point(
            landmarks, "left_wrist"
        )
        right_wrist = self.point(
            landmarks, "right_wrist"
        )

        left_elbow = self.point(
            landmarks, "left_elbow"
        )
        right_elbow = self.point(
            landmarks, "right_elbow"
        )

        left_raised = bool(
            left_wrist
            and left_shoulder
            and left_wrist["y"] < left_shoulder["y"]
        )

        right_raised = bool(
            right_wrist
            and right_shoulder
            and right_wrist["y"] < right_shoulder["y"]
        )

        return {
            "left_hand_raised": left_raised,
            "right_hand_raised": right_raised,
            "any_hand_raised": (
                left_raised or right_raised
            ),
            "both_hands_raised": (
                left_raised and right_raised
            ),
            "left_arm_visible": bool(
                left_shoulder and left_elbow and left_wrist
            ),
            "right_arm_visible": bool(
                right_shoulder and right_elbow and right_wrist
            )
        }

    # --------------------------------------------------------
    # MAIN SINGLE FRAME ANALYSIS
    # --------------------------------------------------------

    def analyze_pose(self, image):

        landmarks, error = self.extract_landmarks(image)

        if landmarks is None:
            return self.failure(error or "Pose unavailable.")

        posture = self.classify_posture(landmarks)

        upper_body = self.analyze_upper_body(landmarks)

        return {
            "success": True,
            "verified": posture["verified"],
            "reason": posture["reason"],
            "engine": ENGINE_NAME,
            "version": ENGINE_VERSION,
            "posture": posture["posture"],
            "angles": posture["angles"],
            "visibility": posture["visibility"],
            "upper_body": upper_body,
            "landmarks": landmarks,
            "limitations": [
                "Single-frame analysis cannot prove movement.",
                "Posture labels are geometric estimates.",
                "Occlusion and camera angle affect results.",
                "Hand raising is not proof of waving."
            ]
        }

    def verify_standing(self, image):

        result = self.analyze_pose(image)

        result["verified"] = (
            result.get("success", False)
            and result.get("posture") == "standing_like"
        )

        return result

    # --------------------------------------------------------
    # TEMPORAL SEQUENCE ANALYSIS
    # --------------------------------------------------------

    def analyze_sequence(
        self,
        frames: Sequence[Any],
        timestamps: Optional[Sequence[float]] = None,
        fps: Optional[float] = None
    ):

        return analyze_pose_sequence(
            frames=frames,
            timestamps=timestamps,
            fps=fps,
            verifier=self
        )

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
# TEMPORAL FEATURE EXTRACTION
# ============================================================

def get_landmark_xy(landmarks, name):

    item = landmarks.get(name)

    if not item:
        return None

    if item["visibility"] < MIN_LANDMARK_VISIBILITY:
        return None

    return np.array(
        [item["x"], item["y"]],
        dtype=np.float64
    )


def get_temporal_features(landmarks):

    left_hip = get_landmark_xy(
        landmarks, "left_hip"
    )
    right_hip = get_landmark_xy(
        landmarks, "right_hip"
    )

    left_ankle = get_landmark_xy(
        landmarks, "left_ankle"
    )
    right_ankle = get_landmark_xy(
        landmarks, "right_ankle"
    )

    left_wrist = get_landmark_xy(
        landmarks, "left_wrist"
    )
    right_wrist = get_landmark_xy(
        landmarks, "right_wrist"
    )

    left_shoulder = get_landmark_xy(
        landmarks, "left_shoulder"
    )
    right_shoulder = get_landmark_xy(
        landmarks, "right_shoulder"
    )

    hip_points = [
        value for value in (left_hip, right_hip)
        if value is not None
    ]

    shoulder_points = [
        value for value in (
            left_shoulder, right_shoulder
        )
        if value is not None
    ]

    ankle_points = [
        value for value in (
            left_ankle, right_ankle
        )
        if value is not None
    ]

    hip_center = (
        np.mean(hip_points, axis=0)
        if hip_points else None
    )

    shoulder_center = (
        np.mean(shoulder_points, axis=0)
        if shoulder_points else None
    )

    ankle_center = (
        np.mean(ankle_points, axis=0)
        if ankle_points else None
    )

    torso_scale = None

    if hip_center is not None and shoulder_center is not None:

        torso_scale = float(
            np.linalg.norm(
                hip_center - shoulder_center
            )
        )

        if torso_scale < 1e-5:
            torso_scale = None

    return {
        "hip_center": hip_center,
        "ankle_center": ankle_center,
        "left_ankle": left_ankle,
        "right_ankle": right_ankle,
        "left_wrist": left_wrist,
        "right_wrist": right_wrist,
        "left_shoulder": left_shoulder,
        "right_shoulder": right_shoulder,
        "shoulder_center": shoulder_center,
        "torso_scale": torso_scale
    }

    # ============================================================
# TEMPORAL ACTIVITY ANALYSIS
# ============================================================

class PoseSequenceAnalyzer:
    """
    Heuristic temporal analysis across consecutive frames.

    This is not a trained action-recognition model.
    It estimates motion patterns from pose landmarks.
    """

    def __init__(
        self,
        minimum_frames: int = 5,
        movement_threshold: float = 0.035
    ):

        self.minimum_frames = max(
            3, int(minimum_frames)
        )

        self.movement_threshold = float(
            movement_threshold
        )

    @staticmethod
    def normalize_timestamps(
        count,
        timestamps=None,
        fps=None
    ):

        if timestamps is not None:

            if len(timestamps) != count:
                raise ValueError(
                    "Timestamp count must match frame count."
                )

            values = [
                float(value) for value in timestamps
            ]

            if not all(
                np.isfinite(value) for value in values
            ):
                raise ValueError(
                    "Timestamps must be finite."
                )

            if any(
                values[i] <= values[i - 1]
                for i in range(1, len(values))
            ):
                raise ValueError(
                    "Timestamps must be strictly increasing."
                )

            return values

        safe_fps = float(fps or 25.0)

        if not np.isfinite(safe_fps) or safe_fps <= 0:
            safe_fps = 25.0

        return [
            index / safe_fps
            for index in range(count)
        ]

    @staticmethod
    def valid_track(values):

        return [
            value for value in values
            if value is not None
        ]

    @staticmethod
    def movement_statistics(points, timestamps):
        valid = [
            (index, point)
            for index, point in enumerate(points)
            if point is not None
        ]

        if len(valid) < 2:
            return {
                "displacement": 0.0,
                "average_speed": 0.0,
                "vertical_range": 0.0,
                "horizontal_range": 0.0
            }

        coordinates = np.array(
            [item[1] for item in valid],
            dtype=np.float64
        )

        first_index = valid[0][0]
        last_index = valid[-1][0]

        duration = max(
            timestamps[last_index]
            - timestamps[first_index],
            1e-6
        )

        displacement = float(
            np.linalg.norm(
                coordinates[-1] - coordinates[0]
            )
        )

        step_distances = np.linalg.norm(
            np.diff(coordinates, axis=0),
            axis=1
        )

        total_distance = float(
            np.sum(step_distances)
        )

        return {
            "displacement": displacement,
            "average_speed": total_distance / duration,
            "vertical_range": float(
                np.ptp(coordinates[:, 1])
            ),
            "horizontal_range": float(
                np.ptp(coordinates[:, 0])
            )
        }

    def analyze(self, frame_results, timestamps):

        valid_results = [
            item for item in frame_results
            if item.get("success")
            and item.get("landmarks")
        ]

        if len(valid_results) < self.minimum_frames:

            return {
                "success": False,
                "checked": False,
                "activities": [],
                "primary_activity": "insufficient_data",
                "reason": (
                    "Not enough valid pose frames "
                    "for temporal analysis."
                ),
                "valid_frames": len(valid_results)
            }

        features = [
            get_temporal_features(
                item["landmarks"]
            )
            )
            for item in frame_results
        ]

        hip_points = [
            item["hip_center"] for item in features
        ]

        ankle_points = [
            item["ankle_center"] for item in features
        ]

        left_ankles = [
            item["left_ankle"] for item in features
        ]

        right_ankles = [
            item["right_ankle"] for item in features
        ]

        left_wrists = [
            item["left_wrist"] for item in features
        ]

        right_wrists = [
            item["right_wrist"] for item in features
        ]

        torso_scales = [
            item["torso_scale"] for item in features
            if item["torso_scale"] is not None
        ]

        scale = safe_mean(torso_scales) or 0.15

        hip_stats = self.movement_statistics(
            hip_points, timestamps
        )

        ankle_stats = self.movement_statistics(
            ankle_points, timestamps
        )

        normalized_hip_speed = (
            hip_stats["average_speed"] / scale
        )

        normalized_ankle_speed = (
            ankle_stats["average_speed"] / scale
        )

        normalized_hip_vertical_range = (
            hip_stats["vertical_range"] / scale
        )

        # ----------------------------------------------------
        # WALKING / RUNNING MOTION ESTIMATES
        # ----------------------------------------------------

        left_motion = self.movement_statistics(
            left_ankles, timestamps
        )

        right_motion = self.movement_statistics(
            right_ankles, timestamps
        )

        left_speed = left_motion["average_speed"] / scale
        right_speed = right_motion["average_speed"] / scale

        alternating_leg_motion = (
            left_speed > self.movement_threshold
            and right_speed > self.movement_threshold
        )

        movement_score = (
            normalized_hip_speed
            + normalized_ankle_speed
        ) / 2.0

        activities = []

        if (
            alternating_leg_motion
            and movement_score > 0.12
        ):

            if movement_score > 0.65:

                activities.append({
                    "name": "running_like",
                    "confidence": 0.55,
                    "evidence": (
                        "Strong repeated hip and ankle "
                        "movement across frames."
                    )
                })

            else:

                activities.append({
                    "name": "walking_like",
                    "confidence": 0.50,
                    "evidence": (
                        "Repeated lower-limb movement "
                        "across consecutive frames."
                    )
                })
                elif (
            movement_score > 0.05
            and normalized_hip_speed > 0.04
        ):

            activities.append({
                "name": "body_movement",
                "confidence": 0.40,
                "evidence": (
                    "Body movement detected, but a "
                    "specific locomotion pattern "
                    "was not established."
                )
            })

        # ----------------------------------------------------
        # JUMP-LIKE MOVEMENT
        # ----------------------------------------------------

        if normalized_hip_vertical_range > 0.45:

            activities.append({
                "name": "vertical_body_movement",
                "confidence": 0.45,
                "evidence": (
                    "Large vertical hip displacement "
                    "across the sampled frames."
                )
            })

        # ----------------------------------------------------
        # HAND MOVEMENT / WAVING HEURISTIC
        # ----------------------------------------------------

        def wrist_motion(points):

            stats = self.movement_statistics(
                points, timestamps
            )

            return stats["horizontal_range"] / scale

        left_wave_motion = wrist_motion(left_wrists)
        right_wave_motion = wrist_motion(right_wrists)

        left_raised_count = 0
        right_raised_count = 0

        for feature in features:

            if (
                feature["left_wrist"] is not None
                and feature["left_shoulder"] is not None
                and feature["left_wrist"][1]
                < feature["left_shoulder"][1]
            ):
                left_raised_count += 1

            if (
                feature["right_wrist"] is not None
                and feature["right_shoulder"] is not None
                and feature["right_wrist"][1]
                < feature["right_shoulder"][1]
            ):
                right_raised_count += 1

        count = max(1, len(features))

        left_raise_ratio = left_raised_count / count
        right_raise_ratio = right_raised_count / count

        if (
            left_raise_ratio >= 0.60
            and left_wave_motion > 0.25
        ):

            activities.append({
                "name": "left_arm_waving_like",
                "confidence": 0.45,
                "evidence": (
                    "Raised left wrist with horizontal "
                    "movement across sampled frames."
                )
            })

        if (
            right_raise_ratio >= 0.60
            and right_wave_motion > 0.25
        ):

            activities.append({
                "name": "right_arm_waving_like",
                "confidence": 0.45,
                "evidence": (
                    "Raised right wrist with horizontal "
                    "movement across sampled frames."
                )
            })

        # ----------------------------------------------------
        # POSTURE TRANSITIONS
        # ----------------------------------------------------

        posture_sequence = [
            item.get("posture", "unknown")
            for item in frame_results
            if item.get("success")
        ]

        transitions = []

        for index in range(1, len(posture_sequence)):

            previous = posture_sequence[index - 1]
            current = posture_sequence[index]

            if previous != current:

                transitions.append({
                    "from": previous,
                    "to": current,
                    "frame_index": index,
                    "timestamp": timestamps[index]
                })

        # ----------------------------------------------------
        # PRIMARY ACTIVITY
        # ----------------------------------------------------

        if activities:

            primary_activity = max(
                activities,
                key=lambda item: item["confidence"]
            )["name"]

        else:

            primary_activity = "no_specific_activity_established"

        # ----------------------------------------------------
        # TEMPORAL REPORT
        # ----------------------------------------------------

        return {
            "success": True,
            "checked": True,
            "engine": ENGINE_NAME,
            "version": ENGINE_VERSION,
            "primary_activity": primary_activity,
            "activities": activities,
            "posture_sequence": posture_sequence,
            "transitions": transitions,
            "motion": {
                "normalized_hip_speed": round(
                    normalized_hip_speed, 4
                ),
                "normalized_ankle_speed": round(
                    normalized_ankle_speed, 4
                ),
                "normalized_vertical_range": round(
                    normalized_hip_vertical_range, 4
                ),
                "movement_score": round(
                    movement_score, 4
                )
            },
            "upper_body": {
                "left_hand_raised_ratio": round(
                    left_raise_ratio, 3
                ),
                "right_hand_raised_ratio": round(
                    right_raise_ratio, 3
                ),
                "left_wrist_horizontal_motion": round(
                    left_wave_motion, 3
                ),
                "right_wrist_horizontal_motion": round(
                    right_wave_motion, 3
                )
            },
            "valid_frames": len(valid_results),
            "total_frames": len(frame_results),
            "start_timestamp": timestamps[0],
            "end_timestamp": timestamps[-1],
            "duration_seconds": round(
                timestamps[-1] - timestamps[0], 3
            ),
            "limitations": [
                "Heuristic landmark-based activity estimates.",
                "Not a trained action-recognition model.",
                "Camera movement can affect motion estimates.",
                "Sparse frame sampling can miss short actions.",
                "A single person is assumed in each supplied frame.",
                "Walking and running labels require further validation."
            ]
        }


# ============================================================
# FRAME INPUT NORMALIZATION
# ============================================================

def extract_frame_input(frame):

    if isinstance(frame, dict):

        image = frame.get(
            "image",
            frame.get("frame")
        )

        timestamp = frame.get("timestamp")

        return image, timestamp

    return frame, None


# ============================================================
# PUBLIC TEMPORAL API
# ============================================================

def analyze_pose_sequence(
    frames: Sequence[Any],
    timestamps: Optional[Sequence[float]] = None,
    fps: Optional[float] = None,
    verifier: Optional[PoseVerifier] = None
) -> Dict[str, Any]:
    """
    Analyze a sequence of frames.

    frames may contain:
      - NumPy images
      - PIL images
      - Dictionaries containing image/frame and timestamp

    The caller may provide an existing PoseVerifier.
    """

    if not isinstance(frames, (list, tuple)) or not frames:

        return {
            "success": False,
            "checked": False,
            "reason": "No frames supplied.",
            "activities": []
        }

    images = []
    embedded_timestamps = []

    for frame in frames:

        image, timestamp = extract_frame_input(frame)

        images.append(image)
        embedded_timestamps.append(timestamp)

    if timestamps is None:

        if all(
            value is not None
            for value in embedded_timestamps
        ):

            timestamps = embedded_timestamps

    try:

        normalized_timestamps = (
            PoseSequenceAnalyzer.normalize_timestamps(
                len(images),
                timestamps,
                fps
            )
        )

    except Exception as error:
        return {
            "success": False,
            "checked": False,
            "reason": str(error),
            "activities": []
        }

    owns_verifier = verifier is None

    if verifier is None:

        try:
            verifier = PoseVerifier()

        except Exception as error:

            LOGGER.exception(
                "Temporal pose model initialization failed."
            )

            return {
                "success": False,
                "checked": False,
                "reason": str(error),
                "activities": []
            }

    frame_results = []

    try:

        for index, image in enumerate(images):

            result = verifier.analyze_pose(image)

            result["frame_index"] = index

            result["timestamp"] = (
                normalized_timestamps[index]
            )

            frame_results.append(result)

        analyzer = PoseSequenceAnalyzer()

        temporal_result = analyzer.analyze(
            frame_results,
            normalized_timestamps
        )

        return {
            "success": temporal_result.get(
                "success", False
            ),
            "engine": ENGINE_NAME,
            "version": ENGINE_VERSION,
            "frame_results": frame_results,
            "temporal_analysis": temporal_result,
            "activities": temporal_result.get(
                "activities", []
            ),
            "primary_activity": temporal_result.get(
                "primary_activity", "unknown"
            ),
            "transitions": temporal_result.get(
                "transitions", []
            ),
            "timestamps": normalized_timestamps
        }

    except Exception as error:

        LOGGER.exception(
            "Temporal sequence analysis failed."
        )

        return {
            "success": False,
            "checked": False,
            "reason": str(error),
            "frame_results": frame_results,
            "activities": []
        }

    finally:

        if owns_verifier and verifier is not None:
            verifier.close()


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
        "capabilities": [
            "Human pose landmark detection",
            "Landmark visibility analysis",
            "Knee-angle estimation",
            "Torso orientation estimation",
            "Standing-like posture estimation",
            "Sitting-like posture estimation",
            "Lying-like posture estimation",
            "Squatting-like posture estimation",
            "Kneeling-like posture estimation",
            "Bending-like posture estimation",
            "Raised-hand estimation",
            "Temporal landmark sequence analysis",
            "Walking-like movement heuristic",
            "Running-like movement heuristic",
            "Vertical movement estimation",
            "Arm movement and waving-like heuristic",
            "Posture transition reporting",
            "Timestamped frame analysis"
        ],
        "temporal_api": [
            "PoseVerifier.analyze_sequence",
            "PoseSequenceAnalyzer",
            "analyze_pose_sequence"
        ],
        "limitations": [
            "Temporal activities are heuristic estimates.",
            "No trained action-recognition network is included.",
            "Jumping is not independently confirmed.",
            "Street crossing requires scene and trajectory analysis.",
            "Camera movement may affect motion estimates.",
            "No identity recognition."
        ]
    }


# ============================================================
# PUBLIC TEMPORAL ANALYSIS API
# ============================================================

def analyze_pose_sequence(
    frames: Sequence[Any],
    timestamps: Optional[Sequence[float]] = None,
    fps: Optional[float] = None,
    verifier: Optional[PoseVerifier] = None
) -> Dict[str, Any]:

    if not frames:
        return {
            "success": False,
            "reason": "No frames supplied.",
            "engine": ENGINE_NAME,
            "version": ENGINE_VERSION
        }

    if fps is not None:
        try:
            fps = float(fps)
            if not np.isfinite(fps) or fps <= 0:
                fps = None
        except (TypeError, ValueError):
            fps = None

    if timestamps is not None:
        if len(timestamps) != len(frames):
            return {
                "success": False,
                "reason": "Frame and timestamp counts do not match.",
                "engine": ENGINE_NAME,
                "version": ENGINE_VERSION
            }

    resolved_timestamps = []

    for index, frame in enumerate(frames):

        timestamp = None

        if timestamps is not None:
            timestamp = timestamps[index]

        elif isinstance(frame, dict):
            timestamp = frame.get("timestamp")

        if timestamp is None:
            if fps is None:
                timestamp = float(index)
            else:
                timestamp = index / fps

        try:
            timestamp = float(timestamp)

            if not np.isfinite(timestamp):
                raise ValueError("Invalid timestamp.")

        except (TypeError, ValueError):
            return {
                "success": False,
                "reason": f"Invalid timestamp at frame {index}.",
                "engine": ENGINE_NAME,
                "version": ENGINE_VERSION
            }

        resolved_timestamps.append(timestamp)

    if any(
        resolved_timestamps[index] <= resolved_timestamps[index - 1]
        for index in range(1, len(resolved_timestamps))
    ):
        return {
            "success": False,
            "reason": "Timestamps must be strictly increasing.",
            "engine": ENGINE_NAME,
            "version": ENGINE_VERSION
        }

    owns_verifier = verifier is None

    if verifier is None:
        try:
            verifier = PoseVerifier()
        except Exception as error:
            LOGGER.exception("Could not initialize pose verifier.")

            return {
                "success": False,
                "reason": str(error),
                "engine": ENGINE_NAME,
                "version": ENGINE_VERSION
            }

    frame_results = []

    try:
        for index, frame in enumerate(frames):

            if isinstance(frame, dict):
                image = frame.get(
                    "image",
                    frame.get("frame")
                )
            else:
                image = frame

            result = verifier.analyze_pose(image)

            result["frame_index"] = index
            result["timestamp"] = resolved_timestamps[index]

            frame_results.append(result)

        usable_results = [
            result
            for result in frame_results
            if result.get("success")
        ]

        if len(usable_results) < 3:
            return {
                "success": False,
                "reason": "Fewer than three frames produced usable pose landmarks.",
                "frame_results": frame_results,
                "engine": ENGINE_NAME,
                "version": ENGINE_VERSION
            }

        usable_timestamps = [
            result["timestamp"]
            for result in usable_results
        ]

        analyzer = PoseSequenceAnalyzer()

        temporal = analyzer.analyze(
            usable_results,
            usable_timestamps
        )

        return {
            "success": temporal.get("success", False),
            "engine": ENGINE_NAME,
            "version": ENGINE_VERSION,
            "frame_count": len(frames),
            "usable_frame_count": len(usable_results),
            "failed_frame_count": (
                len(frames) - len(usable_results)
            ),
            "frame_results": frame_results,
            "temporal_analysis": temporal,
            "activity": temporal.get(
                "activity",
                "undetermined"
            ),
            "activities": temporal.get(
                "activities",
                []
            ),
            "transitions": temporal.get(
                "transitions",
                []
            ),
            "statistics": temporal.get(
                "statistics",
                {}
            ),
            "time_range": temporal.get(
                "time_range",
                {}
            ),
            "limitations": temporal.get(
                "limitations",
                []
            )
        }

    except Exception as error:

        LOGGER.exception("Temporal pose analysis failed.")

        return {
            "success": False,
            "reason": str(error),
            "engine": ENGINE_NAME,
            "version": ENGINE_VERSION
        }

    finally:
        if owns_verifier and verifier is not None:
            verifier.close()


# ============================================================
# ENGINE DIAGNOSTICS
# ============================================================

def pose_engine_status() -> Dict[str, Any]:

    try:
        mediapipe_version = getattr(
            mp,
            "__version__",
            "unknown"
        )

        opencv_version = getattr(
            cv2,
            "__version__",
            "unknown"
        )

        return {
            "success": True,
            "engine": ENGINE_NAME,
            "version": ENGINE_VERSION,
            "model": "MediaPipe Pose",
            "model_complexity": MODEL_COMPLEXITY,
            "mediapipe_version": mediapipe_version,
            "opencv_version": opencv_version,
            "minimum_detection_confidence": (
                MIN_DETECTION_CONFIDENCE
            ),
            "minimum_tracking_confidence": (
                MIN_TRACKING_CONFIDENCE
            ),
            "minimum_landmark_visibility": (
                MIN_LANDMARK_VISIBILITY
            ),
            "capabilities": [
                "single_frame_pose_estimation",
                "posture_geometry_estimation",
                "upper_body_observations",
                "temporal_landmark_analysis",
                "posture_transition_estimation",
                "movement_variation_analysis"
            ],
            "limitations": [
                "Temporal activity labels are heuristic.",
                "No dedicated trained action-recognition model is included.",
                "No identity recognition is performed.",
                "Results depend on visibility, camera angle and frame quality."
            ]
        }

    except Exception as error:

        return {
            "success": False,
            "engine": ENGINE_NAME,
            "version": ENGINE_VERSION,
            "error": str(error)
        }


# ============================================================
# BACKWARD COMPATIBILITY
# ============================================================

def verify_pose(image):

    verifier = None

    try:
        verifier = PoseVerifier()
        return verifier.analyze_pose(image)

    except Exception as error:

        LOGGER.exception("Pose verification failed.")

        return {
            "success": False,
            "verified": False,
            "posture": "unknown",
            "reason": str(error),
            "engine": ENGINE_NAME,
            "version": ENGINE_VERSION
        }

    finally:
        if verifier is not None:
            verifier.close()


# ============================================================
# END OF AURA POSE ENGINE V7.0
# ============================================================


# ============================================================
# END OF AURA HUMAN POSE & TEMPORAL ENGINE V7.0
# ============================================================

      
