from __future__ import annotations

import cv2
import numpy as np

from .models import PoseMetrics


class PoseAnalyzer:
    """Basic frame-level posture estimation using MediaPipe Pose."""

    def __init__(self) -> None:
        self.pose = None
        try:
            import mediapipe as mp

            self.mp_pose = mp.solutions.pose
            self.pose = self.mp_pose.Pose(
                static_image_mode=False,
                model_complexity=0,
                enable_segmentation=False,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
        except Exception as exc:
            print(f"[CUPCAM] MediaPipe Pose indisponivel. Postura usara valor neutro. Detalhe: {exc}")

    def analyze(self, frame: np.ndarray) -> PoseMetrics:
        if self.pose is None:
            return PoseMetrics()

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self.pose.process(rgb)
        if not result.pose_landmarks:
            return PoseMetrics(posture_score=0.65)

        lm = result.pose_landmarks.landmark
        left_shoulder = lm[self.mp_pose.PoseLandmark.LEFT_SHOULDER]
        right_shoulder = lm[self.mp_pose.PoseLandmark.RIGHT_SHOULDER]
        nose = lm[self.mp_pose.PoseLandmark.NOSE]
        left_hip = lm[self.mp_pose.PoseLandmark.LEFT_HIP]
        right_hip = lm[self.mp_pose.PoseLandmark.RIGHT_HIP]

        shoulder_width = abs(left_shoulder.x - right_shoulder.x)
        shoulder_center_x = (left_shoulder.x + right_shoulder.x) / 2
        hip_center_x = (left_hip.x + right_hip.x) / 2

        lean_amount = abs(shoulder_center_x - hip_center_x)
        head_offset = abs(nose.x - shoulder_center_x)
        turned_amount = 1.0 - min(1.0, shoulder_width / 0.28)

        leaning = lean_amount > 0.08 or head_offset > 0.12
        body_turned = turned_amount > 0.45

        posture_score = 1.0
        if leaning:
            posture_score -= 0.25
        if body_turned:
            posture_score -= 0.20

        return PoseMetrics(
            posture_score=max(0.0, posture_score),
            turned_score=max(0.0, min(1.0, turned_amount)),
            leaning=leaning,
            body_turned=body_turned,
        )
