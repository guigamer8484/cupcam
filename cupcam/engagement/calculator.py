from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from cupcam.detection.models import VisualMetrics


@dataclass(slots=True)
class EngagementResult:
    percentage: float
    face_attention: float
    posture_attention: float
    movement_attention: float
    baseline: float
    delta_from_baseline: float
    trend: str


class EngagementCalculator:
    """Combines approximate collective signals into one engagement estimate."""

    def __init__(self, history_size: int = 90) -> None:
        self.history: deque[float] = deque(maxlen=history_size)
        self.best_rolling_reference = 0.0

    def calculate(self, metrics: VisualMetrics) -> EngagementResult:
        face_attention = self._face_attention(metrics)
        posture_attention = metrics.pose.posture_score
        movement_attention = self._movement_attention(metrics.movement_score, metrics.abrupt_motion)

        percentage = (
            face_attention * 0.55
            + posture_attention * 0.20
            + movement_attention * 0.20
            + self._visibility_factor(metrics) * 0.05
        ) * 100.0

        percentage = max(0.0, min(100.0, percentage))
        self.history.append(percentage)
        rolling_average = sum(self.history) / len(self.history)
        self.best_rolling_reference = max(self.best_rolling_reference, rolling_average)

        baseline = self.best_rolling_reference or percentage
        delta = percentage - baseline
        trend = self._trend()

        return EngagementResult(
            percentage=percentage,
            face_attention=face_attention * 100.0,
            posture_attention=posture_attention * 100.0,
            movement_attention=movement_attention * 100.0,
            baseline=baseline,
            delta_from_baseline=delta,
            trend=trend,
        )

    def _face_attention(self, metrics: VisualMetrics) -> float:
        if metrics.faces.count > 0:
            visible_faces = metrics.faces.count
            attentive = metrics.faces.front_count
            attentive -= metrics.faces.down_count * 0.75
            attentive -= metrics.faces.eyes_closed_count * 0.75
            attentive -= metrics.faces.side_count * 0.35
            return max(0.0, min(1.0, attentive / visible_faces))

        if metrics.people.count > 0:
            return 0.55

        return 0.35

    def _movement_attention(self, movement_score: float, abrupt_motion: bool) -> float:
        attention = 1.0 - min(1.0, movement_score)
        if abrupt_motion:
            attention -= 0.20
        return max(0.0, min(1.0, attention))

    def _visibility_factor(self, metrics: VisualMetrics) -> float:
        if metrics.people.count <= 0:
            return 0.25
        ratio = metrics.faces.count / max(1, metrics.people.count)
        return max(0.0, min(1.0, ratio))

    def _trend(self) -> str:
        if len(self.history) < 12:
            return "stable"
        recent = list(self.history)[-6:]
        previous = list(self.history)[-12:-6]
        recent_avg = sum(recent) / len(recent)
        previous_avg = sum(previous) / len(previous)
        if recent_avg - previous_avg >= 4:
            return "up"
        if previous_avg - recent_avg >= 4:
            return "down"
        return "stable"
