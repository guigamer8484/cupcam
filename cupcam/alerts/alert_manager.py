from __future__ import annotations

import time
from dataclasses import dataclass

from cupcam.engagement.calculator import EngagementResult


@dataclass(slots=True)
class Alert:
    message: str
    engagement: float
    baseline: float
    timestamp: float


class AlertManager:
    """Anti-spam alert manager for collective engagement drops."""

    def __init__(self, drop_points: float = 20.0, cooldown_seconds: float = 45.0) -> None:
        self.drop_points = drop_points
        self.cooldown_seconds = cooldown_seconds
        self.last_alert_at = 0.0
        self.current_message = ""
        self.current_message_until = 0.0

    def evaluate(self, result: EngagementResult) -> Alert | None:
        now = time.time()
        drop = result.baseline - result.percentage
        if drop < self.drop_points:
            return None
        if now - self.last_alert_at < self.cooldown_seconds:
            return None

        self.last_alert_at = now
        self.current_message = "Queda de engajamento detectada."
        self.current_message_until = now + 7
        return Alert(
            message=self.current_message,
            engagement=result.percentage,
            baseline=result.baseline,
            timestamp=now,
        )

    def visible_message(self) -> str:
        if time.time() <= self.current_message_until:
            return self.current_message
        return ""
