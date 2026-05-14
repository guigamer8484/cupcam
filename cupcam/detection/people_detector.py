from __future__ import annotations

import cv2
import numpy as np

from .models import Box, PeopleMetrics


class PeopleDetector:
    """Detects people with YOLOv8 and falls back to OpenCV HOG if needed."""

    def __init__(self, model_name: str = "yolov8n.pt", confidence: float = 0.35) -> None:
        self.confidence = confidence
        self.model = None
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

        try:
            from ultralytics import YOLO

            self.model = YOLO(model_name)
        except Exception as exc:
            print(f"[CUPCAM] YOLOv8 indisponivel, usando fallback OpenCV. Detalhe: {exc}")

    def detect(self, frame: np.ndarray) -> PeopleMetrics:
        if self.model is not None:
            return self._detect_with_yolo(frame)
        return self._detect_with_hog(frame)

    def _detect_with_yolo(self, frame: np.ndarray) -> PeopleMetrics:
        results = self.model.predict(frame, conf=self.confidence, classes=[0], verbose=False)
        boxes: list[Box] = []

        for result in results:
            if result.boxes is None:
                continue
            for item in result.boxes:
                x1, y1, x2, y2 = item.xyxy[0].cpu().numpy().astype(int).tolist()
                boxes.append((x1, y1, x2, y2))

        return PeopleMetrics(count=len(boxes), boxes=boxes)

    def _detect_with_hog(self, frame: np.ndarray) -> PeopleMetrics:
        small = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
        rects, weights = self.hog.detectMultiScale(
            small,
            winStride=(8, 8),
            padding=(8, 8),
            scale=1.05,
        )

        boxes: list[Box] = []
        for (x, y, w, h), weight in zip(rects, weights):
            if float(weight) < 0.4:
                continue
            boxes.append((int(x * 2), int(y * 2), int((x + w) * 2), int((y + h) * 2)))

        return PeopleMetrics(count=len(boxes), boxes=boxes)
