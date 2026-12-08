
# ============================================================
# HK AURA AI — HUMAN POSE VERIFICATION
# VERSION 3.0
# ============================================================

import cv2
import numpy as np
import mediapipe as mp


class PoseVerifier:

    def __init__(self):

        self.mp_pose = mp.solutions.pose

        self.pose = self.mp_pose.Pose(
            static_image_mode=True,
            model_complexity=1,
            enable_segmentation=False,
            min_detection_confidence=0.60
        )

    # --------------------------------------------------------
    # IMAGE VALIDATION
    # --------------------------------------------------------

    def prepare_image(self, image):

        if image is None:
            return None

        if not isinstance(image, np.ndarray):
            return None

        if image.size == 0:
            return None

        if image.ndim == 2:

            image = cv2.cvtColor(
                image,
                cv2.COLOR_GRAY2BGR
            )

        elif image.ndim == 3 and image.shape[2] == 4:

            image = cv2.cvtColor(
                image,
                cv2.COLOR_BGRA2BGR
            )

        if image.ndim != 3 or image.shape[2] != 3:
            return None

        return np.ascontiguousarray(image)

    # --------------------------------------------------------
    # STANDING POSE VERIFICATION
    # --------------------------------------------------------

    def verify_standing(self, image):

        image = self.prepare_image(image)

        if image is None:

            return {
                "verified": False,
                "reason": "Invalid image"
            }

        try:

            rgb = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2RGB
            )

            result = self.pose.process(rgb)

            if not result.pose_landmarks:

                return {
                    "verified": False,
                    "reason": "Pose landmarks not detected"
                }

            landmarks = result.pose_landmarks.landmark

            pose = self.mp_pose.PoseLandmark

            left_hip = landmarks[pose.LEFT_HIP.value]
            right_hip = landmarks[pose.RIGHT_HIP.value]

            left_knee = landmarks[pose.LEFT_KNEE.value]
            right_knee = landmarks[pose.RIGHT_KNEE.value]

            left_ankle = landmarks[pose.LEFT_ANKLE.value]
            right_ankle = landmarks[pose.RIGHT_ANKLE.value]

            required = [
                left_hip,
                right_hip,
                left_knee,
                right_knee,
                left_ankle,
                right_ankle
            ]

            visibility = min(
                float(point.visibility)
                for point in required
            )

            if visibility < 0.55:

                return {
                    "verified": False,
                    "reason": "Leg landmarks are not sufficiently visible",
                    "visibility": round(visibility, 3)
                }

            hip_y = (
                left_hip.y + right_hip.y
            ) / 2

            knee_y = (
                left_knee.y + right_knee.y
            ) / 2

            ankle_y = (
                left_ankle.y + right_ankle.y
            ) / 2

            hip_to_knee = knee_y - hip_y

            knee_to_ankle = ankle_y - knee_y

            # A basic standing-like posture check.
            # It is not a complete human action classifier.

            standing_like = (
                hip_to_knee > 0.03
                and knee_to_ankle > 0.03
            )

            return {
                "verified": bool(standing_like),
                "reason": (
                    "Standing-like pose detected"
                    if standing_like
                    else "Standing-like pose not established"
                ),
                "visibility": round(visibility, 3),
                "hip_to_knee": round(
                    float(hip_to_knee),
                    3
                ),
                "knee_to_ankle": round(
                    float(knee_to_ankle),
                    3
                )
            }

        except Exception as error:

            return {
                "verified": False,
                "reason": f"Pose verification error: {error}"
            }

    # --------------------------------------------------------
    # RESOURCE CLEANUP
    # --------------------------------------------------------

    def close(self):

        try:
            self.pose.close()
        except Exception:
            pass
            
