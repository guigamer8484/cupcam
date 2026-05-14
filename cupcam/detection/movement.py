from __future__ import annotations

import cv2
import numpy as np


class MovementAnalyzer:
    """Measures global motion between frames as a collective signal."""

    def __init__(self, resize_width: int = 320, abrupt_threshold: float = 0.18) -> None:
        self.resize_width = resize_width
        self.abrupt_threshold = abrupt_threshold
        self.previous_gray: np.ndarray | None = None

    def analyze(self, frame: np.ndarray) -> tuple[float, bool]:
        height, width = frame.shape[:2]
        scale = self.resize_width / max(1, width)
        resized = cv2.resize(frame, (self.resize_width, max(1, int(height * scale))))
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)

        if self.previous_gray is None:
            self.previous_gray = gray
            return 0.0, False

        diff = cv2.absdiff(self.previous_gray, gray)
        self.previous_gray = gray

        raw_score = float(np.mean(diff) / 255.0)
        score = min(1.0, raw_score * 6.0)
        return score, score >= self.abrupt_threshold
