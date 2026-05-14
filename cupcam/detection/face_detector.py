from __future__ import annotations

import time

import cv2
import numpy as np

from .models import FaceMetrics, FaceState


class FaceAnalyzer:
    """Approximate collective face analysis using MediaPipe Face Mesh."""

    def __init__(
        self,
        max_faces: int = 10,
        min_detection_confidence: float = 0.5,
        closed_eye_seconds: float = 1.2,
    ) -> None:
        self.closed_eye_seconds = closed_eye_seconds
        self.eye_closed_since: dict[int, float] = {}
        self.face_mesh = None
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )

        try:
            import mediapipe as mp

            self.face_mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=max_faces,
                refine_landmarks=True,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=0.5,
            )
        except Exception as exc:
            print(f"[CUPCAM] MediaPipe Face Mesh indisponivel, usando Haar. Detalhe: {exc}")

    def analyze(self, frame: np.ndarray) -> FaceMetrics:
        if self.face_mesh is None:
            return self._analyze_with_haar(frame)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self.face_mesh.process(rgb)
        if not result.multi_face_landmarks:
            self.eye_closed_since.clear()
            return FaceMetrics()

        height, width = frame.shape[:2]
        states: list[FaceState] = []

        for index, landmarks in enumerate(result.multi_face_landmarks):
            points = [(int(lm.x * width), int(lm.y * height)) for lm in landmarks.landmark]
            box = self._box_from_points(points, width, height)
            direction = self._estimate_direction(points, box)
            eyes_closed_now = self._eyes_are_closed(points)
            eyes_closed = self._track_closed_eyes(index, eyes_closed_now)
            states.append(FaceState(box=box, direction=direction, eyes_closed=eyes_closed))

        active_indexes = set(range(len(states)))
        for key in list(self.eye_closed_since):
            if key not in active_indexes:
                self.eye_closed_since.pop(key, None)

        return FaceMetrics(count=len(states), states=states)

    def _analyze_with_haar(self, frame: np.ndarray) -> FaceMetrics:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5)
        states = [
            FaceState(box=(int(x), int(y), int(x + w), int(y + h)), direction="front")
            for (x, y, w, h) in faces
        ]
        return FaceMetrics(count=len(states), states=states)

    def _box_from_points(self, points: list[tuple[int, int]], width: int, height: int) -> tuple[int, int, int, int]:
        xs = [x for x, _ in points]
        ys = [y for _, y in points]
        return (
            max(0, min(xs)),
            max(0, min(ys)),
            min(width - 1, max(xs)),
            min(height - 1, max(ys)),
        )

    def _estimate_direction(self, points: list[tuple[int, int]], box: tuple[int, int, int, int]) -> str:
        x1, y1, x2, y2 = box
        face_width = max(1, x2 - x1)
        face_height = max(1, y2 - y1)

        nose = points[1]
        left_eye = points[33]
        right_eye = points[263]
        mouth_center = points[13]
        eye_center_x = (left_eye[0] + right_eye[0]) / 2
        eye_center_y = (left_eye[1] + right_eye[1]) / 2

        horizontal_offset = abs(nose[0] - eye_center_x) / face_width
        vertical_offset = (nose[1] - eye_center_y) / face_height
        mouth_to_nose = (mouth_center[1] - nose[1]) / face_height

        if vertical_offset > 0.22 and mouth_to_nose < 0.12:
            return "down"
        if horizontal_offset > 0.10:
            return "side"
        return "front"

    def _eyes_are_closed(self, points: list[tuple[int, int]]) -> bool:
        left_ear = self._eye_aspect_ratio(points, [33, 160, 158, 133, 153, 144])
        right_ear = self._eye_aspect_ratio(points, [362, 385, 387, 263, 373, 380])
        return ((left_ear + right_ear) / 2) < 0.18

    def _eye_aspect_ratio(self, points: list[tuple[int, int]], indexes: list[int]) -> float:
        p1, p2, p3, p4, p5, p6 = [np.array(points[index], dtype=np.float32) for index in indexes]
        vertical = np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)
        horizontal = 2.0 * np.linalg.norm(p1 - p4)
        if horizontal == 0:
            return 1.0
        return float(vertical / horizontal)

    def _track_closed_eyes(self, index: int, closed_now: bool) -> bool:
        now = time.monotonic()
        if not closed_now:
            self.eye_closed_since.pop(index, None)
            return False
        self.eye_closed_since.setdefault(index, now)
        return (now - self.eye_closed_since[index]) >= self.closed_eye_seconds
