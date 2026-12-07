
import cv2
import numpy as np
import mediapipe as mp


class PoseVerifier:

    def __init__(self):

        self.mp_pose = mp.solutions.pose

        self.pose = self.mp_pose.Pose(
            static_image_mode=True,
            model_complexity=1,
            min_detection_confidence=0.65
        )

    def verify_standing(self, image):

        if image is None:
            return {
                "verified": False,
                "reason": "No image provided"
            }

        if not isinstance(image, np.ndarray):
            return {
                "verified": False,
                "reason": "Invalid image format"
            }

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

        visibility = min(
            left_hip.visibility,
            right_hip.visibility,
            left_knee.visibility,
            right_knee.visibility,
            left_ankle.visibility,
            right_ankle.visibility
        )

        if visibility < 0.55:

            return {
                "verified": False,
                "reason": "Insufficient pose visibility"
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

        if (
            hip_to_knee > 0.05
            and knee_to_ankle > 0.05
        ):

            return {
                "verified": True,
                "reason": "Standing-like pose detected",
                "visibility": round(
                    float(visibility),
                    3
                )
            }

        return {
            "verified": False,
            "reason": "Standing pose not established"
        }
      
