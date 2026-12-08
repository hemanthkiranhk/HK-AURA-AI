
# ============================================================
# HK HYPERTECH — AURA AI
# ADVANCED HUMAN POSE & TEMPORAL INTELLIGENCE ENGINE
# VERSION 8.0
# ONE VISION. ONE INTELLIGENCE.
# ============================================================

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import mediapipe as mp

from PIL import Image


ENGINE_NAME = "AURA Human Pose & Temporal Intelligence"
ENGINE_VERSION = "8.0"

MODEL_COMPLEXITY = 1
MIN_DETECTION_CONFIDENCE = 0.60
MIN_TRACKING_CONFIDENCE = 0.60
MIN_LANDMARK_VISIBILITY = 0.55

LOGGER = logging.getLogger("AURA.PoseVerification")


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
# IMAGE NORMALIZATION
# ============================================================

def prepare_pose_image(image: Any) -> Optional[np.ndarray]:
    """Return a contiguous BGR uint8 image."""

    if image is None:
        return None

    try:
        if isinstance(image, Image.Image):
            rgb = np.asarray(image.convert("RGB"))
            image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        if not isinstance(image, np.ndarray) or image.size == 0:
            return None

        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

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

        if image.shape[0] < 2 or image.shape[1] < 2:
            return None

        return np.ascontiguousarray(image)

    except Exception:
        LOGGER.exception("Image normalization failed.")
        return None


# ============================================================
# GEOMETRY UTILITIES
# ============================================================

def safe_mean(values) -> Optional[float]:

    valid = []

    for value in values:
        try:
            number = float(value)

            if np.isfinite(number):
                valid.append(number)
        except (TypeError, ValueError):
            continue

    return float(np.mean(valid)) if valid else None


def calculate_angle(first, middle, last) -> Optional[float]:
    """Calculate the angle formed by three 2D points."""

    try:
        a = np.asarray(first, dtype=np.float64)
        b = np.asarray(middle, dtype=np.float64)
        c = np.asarray(last, dtype=np.float64)

        if a.shape != (2,) or b.shape != (2,) or c.shape != (2,):
            return None

        vector_a = a - b
        vector_c = c - b

        norm_a = np.linalg.norm(vector_a)
        norm_c = np.linalg.norm(vector_c)

        if norm_a < 1e-8 or norm_c < 1e-8:
            return None

        cosine = np.dot(vector_a, vector_c) / (
            norm_a * norm_c
        )

        angle = np.degrees(
            np.arccos(np.clip(cosine, -1.0, 1.0))
        )

        return float(angle) if np.isfinite(angle) else None

    except Exception:
        return None


def point_distance(first, second) -> Optional[float]:

    try:
        a = np.asarray(first, dtype=np.float64)
        b = np.asarray(second, dtype=np.float64)

        if a.shape != b.shape:
            return None

        result = float(np.linalg.norm(a - b))

        return result if np.isfinite(result) else None

    except Exception:
        return None


# ============================================================
# POSE VERIFIER
# ============================================================

class PoseVerifier:
    """
    Single-frame human pose estimation.

    Posture labels are geometric estimates, not identity
    recognition or definitive activity verification.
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
            0 <= min_detection_confidence <= 1
            and 0 <= min_tracking_confidence <= 1
        ):
            raise ValueError("Confidence values must be between 0 and 1.")

        self.pose = None
        self.closed = False

        self.pose = mp.solutions.pose.Pose(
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

    # --------------------------------------------------------
    # LANDMARK EXTRACTION
    # --------------------------------------------------------

    def extract_landmarks(self, image):

        if self.closed or self.pose is None:
            return None, "Pose model is unavailable."

        image = prepare_pose_image(image)

        if image is None:
            return None, "Invalid or unsupported image."

        try:
            rgb = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2RGB
            )

            rgb.flags.writeable = False

            result = self.pose.process(rgb)

            if not result.pose_landmarks:
                return None, "Human pose landmarks not detected."

            landmarks = result.pose_landmarks.landmark
            output = {}

            for index, name in LANDMARK_NAMES.items():

                point = landmarks[index]

                values = (
                    float(point.x),
                    float(point.y),
                    float(point.z),
                    float(point.visibility)
                )

                if not all(np.isfinite(v) for v in values):
                    continue

                output[name] = {
                    "x": values[0],
                    "y": values[1],
                    "z": values[2],
                    "visibility": float(
                        np.clip(values[3], 0.0, 1.0)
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

        if item.get("visibility", 0.0) < MIN_LANDMARK_VISIBILITY:
            return None

        return item

    @staticmethod
    def midpoint(first, second):

        if first is None or second is None:
            return None

        return np.array([
            (first["x"] + second["x"]) / 2.0,
            (first["y"] + second["y"]) / 2.0
        ], dtype=np.float64)

    @staticmethod
    def angle_at(first, middle, last):

        if first is None or middle is None or last is None:
            return None

        return calculate_angle(
            [first["x"], first["y"]],
            [middle["x"], middle["y"]],
            [last["x"], last["y"]]
        )

    # --------------------------------------------------------
    # POSTURE ESTIMATION
    # --------------------------------------------------------

    def classify_posture(self, landmarks):

        ls = self.point(landmarks, "left_shoulder")
        rs = self.point(landmarks, "right_shoulder")

        lh = self.point(landmarks, "left_hip")
        rh = self.point(landmarks, "right_hip")

        lk = self.point(landmarks, "left_knee")
        rk = self.point(landmarks, "right_knee")

        la = self.point(landmarks, "left_ankle")
        ra = self.point(landmarks, "right_ankle")

        shoulder = self.midpoint(ls, rs)
        hip = self.midpoint(lh, rh)

        if shoulder is None or hip is None:
            return {
                "posture": "unknown",
                "verified": False,
                "reason": "Insufficient torso landmarks.",
                "angles": {}
            }

        knee_angles = [
            self.angle_at(lh, lk, la),
            self.angle_at(rh, rk, ra)
        ]

        knee_angle = safe_mean(knee_angles)

        torso_vector = shoulder - hip

        torso_dx = abs(float(torso_vector[0]))
        torso_dy = abs(float(torso_vector[1]))

        torso_angle = float(
            np.degrees(
                np.arctan2(torso_dx, torso_dy + 1e-8)
            )
        )

        torso_horizontal = (
            torso_dx > torso_dy * 1.25
        )

        hip_height = float(hip[1])
        shoulder_height = float(shoulder[1])

        knee_heights = [
            point["y"]
            for point in (lk, rk)
            if point is not None
        ]

        ankle_heights = [
            point["y"]
            for point in (la, ra)
            if point is not None
        ]

        hip_knee_gap = safe_mean([
            abs(hip_height - value)
            for value in knee_heights
        ])

        ankle_knee_gap = safe_mean([
            abs(value - knee["y"])
            for value, knee in zip(
                ankle_heights,
                [point for point in (lk, rk) if point is not None]
            )
        ])

        # Conservative classification order:
        # horizontal torso, deep flexion, moderate flexion,
        # torso bend, then extended standing-like posture.

        if torso_horizontal:

            posture = "lying_like"
            reason = "Torso orientation is close to horizontal."

        elif (
            knee_angle is not None
            and knee_angle < 105
            and hip_knee_gap is not None
            and hip_knee_gap < 0.16
        ):

            posture = "squatting_like"
            reason = "Deep knee flexion and reduced hip-knee separation."

        elif (
            knee_angle is not None
            and knee_angle < 125
            and hip_knee_gap is not None
            and hip_knee_gap < 0.22
            and ankle_knee_gap is not None
            and ankle_knee_gap < 0.16
        ):

            posture = "kneeling_or_crouching_like"
            reason = "Lower-limb geometry suggests a low posture."

        elif (
            knee_angle is not None
            and knee_angle < 130
        ):

            posture = "sitting_or_bent_leg_like"
            reason = "Visible knee geometry indicates flexion."

        elif torso_angle > 35:

            posture = "bending_or_leaning_like"
            reason = "Torso orientation indicates forward or lateral inclination."

        elif (
            knee_angle is not None
            and knee_angle >= 145
            and torso_angle <= 35
        ):

            posture = "standing_like"
            reason = "Torso and knee geometry are consistent with standing."

        else:

            posture = "uncertain"
            reason = "Available landmarks do not support a clear posture estimate."

        return {
            "posture": posture,
            "verified": posture != "uncertain",
            "reason": reason,
            "angles": {
                "left_knee": knee_angles[0],
                "right_knee": knee_angles[1],
                "average_knee": knee_angle,
                "torso": torso_angle
            },
            "geometry": {
                "hip_height": hip_height,
                "shoulder_height": shoulder_height,
                "hip_knee_gap": hip_knee_gap
            }
        }

    # --------------------------------------------------------
    # UPPER BODY OBSERVATIONS
    # --------------------------------------------------------

    def analyze_upper_body(self, landmarks):

        observations = {}

        for side in ("left", "right"):

            shoulder = self.point(
                landmarks, f"{side}_shoulder"
            )

            elbow = self.point(
                landmarks, f"{side}_elbow"
            )

            wrist = self.point(
                landmarks, f"{side}_wrist"
            )

            raised = bool(
                shoulder
                and wrist
                and wrist["y"] < shoulder["y"]
            )

            observations[f"{side}_hand_raised"] = raised

            observations[f"{side}_arm_visible"] = bool(
                shoulder and elbow and wrist
            )

        observations["any_hand_raised"] = (
            observations["left_hand_raised"]
            or observations["right_hand_raised"]
        )

        observations["both_hands_raised"] = (
            observations["left_hand_raised"]
            and observations["right_hand_raised"]
        )

        return observations

    # --------------------------------------------------------
    # MAIN SINGLE-FRAME ANALYSIS
    # --------------------------------------------------------

    def analyze_pose(self, image):

        landmarks, error = self.extract_landmarks(image)

        if landmarks is None:
            return self.failure(
                error or "Pose analysis unavailable."
            )

        posture = self.classify_posture(landmarks)

        return {
            "success": True,
            "verified": posture["verified"],
            "reason": posture["reason"],
            "engine": ENGINE_NAME,
            "version": ENGINE_VERSION,
            "posture": posture["posture"],
            "angles": posture["angles"],
            "geometry": posture.get("geometry", {}),
            "upper_body": self.analyze_upper_body(landmarks),
            "landmarks": landmarks,
            "limitations": [
                "Single-frame analysis cannot establish movement.",
                "Posture categories are geometric estimates.",
                "Occlusion and camera angle can affect classification.",
                "Raised hands do not prove waving."
            ]
        }

    def verify_standing(self, image):

        result = self.analyze_pose(image)

        result["verified"] = (
            result.get("success", False)
            and result.get("posture") == "standing_like"
        )

        return result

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
            LOGGER.exception("Pose model cleanup failed.")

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
# END OF PART 1
# ============================================================


# ============================================================
# TEMPORAL FEATURE EXTRACTION
# ============================================================

def get_landmark_xy(landmarks, name):

    item = landmarks.get(name)

    if not item:
        return None

    if item.get("visibility", 0.0) < MIN_LANDMARK_VISIBILITY:
        return None

    return np.array(
        [item["x"], item["y"]],
        dtype=np.float64
    )


def get_temporal_features(landmarks):

    names = [
        "left_hip", "right_hip",
        "left_ankle", "right_ankle",
        "left_wrist", "right_wrist",
        "left_shoulder", "right_shoulder"
    ]

    points = {
        name: get_landmark_xy(landmarks, name)
        for name in names
    }

    def center(first, second):

        values = [
            points[name]
            for name in (first, second)
            if points[name] is not None
        ]

        return (
            np.mean(values, axis=0)
            if values else None
        )

    hip_center = center("left_hip", "right_hip")
    shoulder_center = center(
        "left_shoulder", "right_shoulder"
    )
    ankle_center = center("left_ankle", "right_ankle")

    torso_scale = None

    if hip_center is not None and shoulder_center is not None:

        torso_scale = float(
            np.linalg.norm(hip_center - shoulder_center)
        )

        if torso_scale < 1e-5:
            torso_scale = None

    return {
        **points,
        "hip_center": hip_center,
        "shoulder_center": shoulder_center,
        "ankle_center": ankle_center,
        "torso_scale": torso_scale
    }


# ============================================================
# TEMPORAL ACTIVITY ANALYZER
# ============================================================

class PoseSequenceAnalyzer:
    """
    Estimates motion patterns across consecutive frames.

    These are heuristic observations, not outputs from a
    trained action-recognition network.
    """

    def __init__(
        self,
        minimum_frames: int = 5,
        movement_threshold: float = 0.035
    ):

        self.minimum_frames = max(3, int(minimum_frames))
        self.movement_threshold = float(movement_threshold)

    @staticmethod
    def normalize_timestamps(count, timestamps=None, fps=None):

        if timestamps is not None:

            if len(timestamps) != count:
                raise ValueError(
                    "Timestamp count must match frame count."
                )

            values = [float(value) for value in timestamps]

            if not all(np.isfinite(value) for value in values):
                raise ValueError("Timestamps must be finite.")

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

        return [index / safe_fps for index in range(count)]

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
                "horizontal_range": 0.0,
                "valid_points": len(valid)
            }

        coordinates = np.asarray(
            [item[1] for item in valid],
            dtype=np.float64
        )

        first_index = valid[0][0]
        last_index = valid[-1][0]

        duration = max(
            timestamps[last_index] - timestamps[first_index],
            1e-6
        )

        displacement = float(
            np.linalg.norm(
                coordinates[-1] - coordinates[0]
            )
        )

        distances = np.linalg.norm(
            np.diff(coordinates, axis=0),
            axis=1
        )

        return {
            "displacement": displacement,
            "average_speed": float(
                np.sum(distances) / duration
            ),
            "vertical_range": float(
                np.ptp(coordinates[:, 1])
            ),
            "horizontal_range": float(
                np.ptp(coordinates[:, 0])
            ),
            "valid_points": len(valid)
        }

    @staticmethod
    def _transition_report(frame_results, timestamps):

        transitions = []
        previous = None

        for index, result in enumerate(frame_results):

            if not result.get("success"):
                continue

            current = result.get("posture", "unknown")

            if previous is not None:

                previous_index, previous_posture = previous

                if current != previous_posture:

                    transitions.append({
                        "from": previous_posture,
                        "to": current,
                        "frame_index": index,
                        "timestamp": timestamps[index],
                        "previous_frame_index": previous_index
                    })

            previous = (index, current)

        return transitions

    def analyze(self, frame_results, timestamps):

        valid_results = [
            item for item in frame_results
            if item.get("success") and item.get("landmarks")
        ]

        if len(valid_results) < self.minimum_frames:

            return {
                "success": False,
                "checked": False,
                "activities": [],
                "primary_activity": "insufficient_data",
                "reason": "Not enough valid pose frames.",
                "valid_frames": len(valid_results)
            }

        # Keep original frame positions and matching timestamps.
        valid_timestamps = [
            item["timestamp"]
            for item in valid_results
        ]

        features = [
            get_temporal_features(item["landmarks"])
            for item in valid_results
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

        scales = [
            item["torso_scale"]
            for item in features
            if item["torso_scale"] is not None
        ]

        scale = safe_mean(scales) or 0.15

        hip_stats = self.movement_statistics(
            hip_points, valid_timestamps
        )

        ankle_stats = self.movement_statistics(
            ankle_points, valid_timestamps
        )

        normalized_hip_speed = (
            hip_stats["average_speed"] / scale
        )

        normalized_ankle_speed = (
            ankle_stats["average_speed"] / scale
        )

        normalized_vertical_range = (
            hip_stats["vertical_range"] / scale
        )

        left_stats = self.movement_statistics(
            left_ankles, valid_timestamps
        )

        right_stats = self.movement_statistics(
            right_ankles, valid_timestamps
        )

        left_speed = left_stats["average_speed"] / scale
        right_speed = right_stats["average_speed"] / scale

        movement_score = (
            normalized_hip_speed + normalized_ankle_speed
        ) / 2.0

        activities = []

        # ----------------------------------------------------
        # LOCOMOTION ESTIMATES
        # ----------------------------------------------------

        alternating_leg_motion = (
            left_speed > self.movement_threshold
            and right_speed > self.movement_threshold
        )

        if alternating_leg_motion and movement_score > 0.12:

            if movement_score > 0.65:

                activities.append({
                    "name": "running_like",
                    "confidence": 0.55,
                    "evidence": (
                        "Strong lower-body movement across "
                        "the sampled frames."
                    ),
                    "classification_type": "heuristic"
                })

            else:

                activities.append({
                    "name": "walking_like",
                    "confidence": 0.50,
                    "evidence": (
                        "Repeated lower-limb movement across "
                        "consecutive frames."
                    ),
                    "classification_type": "heuristic"
                })

        elif (
            movement_score > 0.05
            and normalized_hip_speed > 0.04
        ):

            activities.append({
                "name": "body_movement",
                "confidence": 0.40,
                "evidence": (
                    "Body movement detected without a clear "
                    "locomotion pattern."
                ),
                "classification_type": "heuristic"
            })

        # ----------------------------------------------------
        # VERTICAL MOVEMENT ESTIMATE
        # ----------------------------------------------------

        if normalized_vertical_range > 0.45:

            activities.append({
                "name": "vertical_body_movement",
                "confidence": 0.45,
                "evidence": (
                    "Large vertical hip displacement "
                    "across sampled frames."
                ),
                "classification_type": "heuristic"
            })

        # ----------------------------------------------------
        # ARM MOVEMENT ESTIMATE
        # ----------------------------------------------------

        def wrist_motion(points):

            stats = self.movement_statistics(
                points, valid_timestamps
            )

            return (
                stats["horizontal_range"] / scale
            )

        left_wave_motion = wrist_motion(left_wrists)
        right_wave_motion = wrist_motion(right_wrists)

        left_raised_count = 0
        right_raised_count = 0

        for feature in features:

            left_wrist = feature["left_wrist"]
            left_shoulder = feature["left_shoulder"]

            right_wrist = feature["right_wrist"]
            right_shoulder = feature["right_shoulder"]

            if (
                left_wrist is not None
                and left_shoulder is not None
                and left_wrist[1] < left_shoulder[1]
            ):
                left_raised_count += 1

            if (
                right_wrist is not None
                and right_shoulder is not None
                and right_wrist[1] < right_shoulder[1]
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
                ),
                "classification_type": "heuristic"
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
                ),
                "classification_type": "heuristic"
            })

        # ----------------------------------------------------
        # POSTURE TRANSITIONS
        # ----------------------------------------------------

        transitions = self._transition_report(
            frame_results,
            timestamps
        )

        # ----------------------------------------------------
        # PRIMARY ACTIVITY
        # ----------------------------------------------------

        if activities:

            primary_activity = max(
                activities,
                key=lambda item: item["confidence"]
            )["name"]

        else:

            primary_activity = (
                "no_specific_activity_established"
            )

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
            "transitions": transitions,
            "motion": {
                "normalized_hip_speed": round(
                    normalized_hip_speed, 4
                ),
                "normalized_ankle_speed": round(
                    normalized_ankle_speed, 4
                ),
                "normalized_vertical_range": round(
                    normalized_vertical_range, 4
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
            "start_timestamp": valid_timestamps[0],
            "end_timestamp": valid_timestamps[-1],
            "duration_seconds": round(
                valid_timestamps[-1] - valid_timestamps[0],
                3
            ),
            "limitations": [
                "Activity labels are heuristic estimates.",
                "No trained action-recognition network is included.",
                "Camera movement can affect motion estimates.",
                "Sparse sampling can miss short actions.",
                "Multiple people require separate pose tracks.",
                "Walking and running require further validation."
            ]
        }


# ============================================================
# END OF PART 2
# ============================================================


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
# TIMESTAMP VALIDATION
# ============================================================

def resolve_timestamps(
    frames,
    timestamps=None,
    fps=None
):

    count = len(frames)

    if timestamps is not None:

        if len(timestamps) != count:
            raise ValueError(
                "Frame and timestamp counts do not match."
            )

        values = list(timestamps)

    else:

        values = []

        for index, frame in enumerate(frames):

            embedded = (
                frame.get("timestamp")
                if isinstance(frame, dict)
                else None
            )

            if embedded is not None:
                values.append(embedded)

            elif fps is not None:
                values.append(index / fps)

            else:
                values.append(float(index))

    normalized = []

    for index, value in enumerate(values):

        try:
            number = float(value)

            if not np.isfinite(number):
                raise ValueError

            normalized.append(number)

        except (TypeError, ValueError):

            raise ValueError(
                f"Invalid timestamp at frame {index}."
            )

    if any(
        normalized[i] <= normalized[i - 1]
        for i in range(1, len(normalized))
    ):
        raise ValueError(
            "Timestamps must be strictly increasing."
        )

    return normalized


# ============================================================
# PUBLIC TEMPORAL ANALYSIS API
# ============================================================

def analyze_pose_sequence(
    frames: Sequence[Any],
    timestamps: Optional[Sequence[float]] = None,
    fps: Optional[float] = None,
    verifier: Optional[PoseVerifier] = None
) -> Dict[str, Any]:
    """
    Analyze a sequence of images using MediaPipe Pose.

    Supported frame formats:
      - NumPy image arrays
      - PIL images
      - Dictionaries containing image/frame and timestamp

    An existing PoseVerifier may be supplied to reuse the model.
    """

    if not isinstance(frames, (list, tuple)) or not frames:

        return {
            "success": False,
            "checked": False,
            "reason": "No frames supplied.",
            "activities": [],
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

    try:

        normalized_timestamps = resolve_timestamps(
            frames,
            timestamps=timestamps,
            fps=fps
        )

    except Exception as error:

        return {
            "success": False,
            "checked": False,
            "reason": str(error),
            "activities": [],
            "engine": ENGINE_NAME,
            "version": ENGINE_VERSION
        }

    owns_verifier = verifier is None

    if verifier is None:

        try:
            verifier = PoseVerifier()

        except Exception as error:

            LOGGER.exception(
                "Could not initialize pose verifier."
            )

            return {
                "success": False,
                "checked": False,
                "reason": str(error),
                "activities": [],
                "engine": ENGINE_NAME,
                "version": ENGINE_VERSION
            }

    frame_results = []

    try:

        for index, frame in enumerate(frames):

            image, _ = extract_frame_input(frame)

            result = verifier.analyze_pose(image)

            result["frame_index"] = index

            result["timestamp"] = (
                normalized_timestamps[index]
            )

            frame_results.append(result)

        usable_results = [
            result
            for result in frame_results
            if result.get("success")
            and result.get("landmarks")
        ]

        usable_timestamps = [
            result["timestamp"]
            for result in usable_results
        ]

        if len(usable_results) < 3:

            return {
                "success": False,
                "checked": False,
                "reason": (
                    "Fewer than three frames produced "
                    "usable pose landmarks."
                ),
                "frame_count": len(frames),
                "usable_frame_count": len(usable_results),
                "frame_results": frame_results,
                "activities": [],
                "engine": ENGINE_NAME,
                "version": ENGINE_VERSION
            }

        analyzer = PoseSequenceAnalyzer(
            minimum_frames=3
        )

        temporal = analyzer.analyze(
            usable_results,
            usable_timestamps
        )

        return {
            "success": temporal.get("success", False),
            "checked": temporal.get("checked", False),
            "engine": ENGINE_NAME,
            "version": ENGINE_VERSION,
            "frame_count": len(frames),
            "usable_frame_count": len(usable_results),
            "failed_frame_count": (
                len(frames) - len(usable_results)
            ),
            "frame_results": frame_results,
            "temporal_analysis": temporal,
            "primary_activity": temporal.get(
                "primary_activity",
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
            "motion": temporal.get(
                "motion",
                {}
            ),
            "upper_body": temporal.get(
                "upper_body",
                {}
            ),
            "timestamps": normalized_timestamps,
            "limitations": temporal.get(
                "limitations",
                []
            )
        }

    except Exception as error:

        LOGGER.exception(
            "Temporal pose analysis failed."
        )

        return {
            "success": False,
            "checked": False,
            "reason": str(error),
            "frame_results": frame_results,
            "activities": [],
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

        return {
            "success": True,
            "engine": ENGINE_NAME,
            "version": ENGINE_VERSION,
            "model": "MediaPipe Pose",
            "model_complexity": MODEL_COMPLEXITY,
            "mediapipe_version": getattr(
                mp, "__version__", "unknown"
            ),
            "opencv_version": getattr(
                cv2, "__version__", "unknown"
            ),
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
                "human_pose_landmark_detection",
                "posture_geometry_estimation",
                "knee_angle_estimation",
                "torso_orientation_estimation",
                "standing_like_posture_estimation",
                "sitting_or_bent_leg_estimation",
                "lying_like_posture_estimation",
                "squatting_like_posture_estimation",
                "kneeling_or_crouching_like_estimation",
                "bending_or_leaning_estimation",
                "raised_hand_observation",
                "temporal_landmark_analysis",
                "walking_like_motion_estimation",
                "running_like_motion_estimation",
                "vertical_body_motion_estimation",
                "arm_motion_estimation",
                "posture_transition_reporting",
                "timestamped_frame_analysis"
            ],
            "temporal_api": [
                "PoseVerifier.analyze_sequence",
                "PoseSequenceAnalyzer",
                "analyze_pose_sequence"
            ],
            "limitations": [
                "Activity labels are heuristic estimates.",
                "No dedicated trained action-recognition model is included.",
                "No identity recognition is performed.",
                "Multiple people require separate pose tracking.",
                "Camera movement and occlusion affect results.",
                "Jumping and street crossing are not independently verified."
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

        LOGGER.exception(
            "Pose verification failed."
        )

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
# END OF AURA POSE ENGINE V8.0
# ============================================================


