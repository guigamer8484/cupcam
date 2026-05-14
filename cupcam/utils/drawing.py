from __future__ import annotations

import cv2
import numpy as np

from cupcam.alerts.alert_manager import AlertManager
from cupcam.detection.models import VisualMetrics
from cupcam.engagement.calculator import EngagementResult


def draw_overlay(
    frame: np.ndarray,
    metrics: VisualMetrics,
    result: EngagementResult,
    alerts: AlertManager,
) -> np.ndarray:
    output = frame.copy()

    for x1, y1, x2, y2 in metrics.people.boxes:
        cv2.rectangle(output, (x1, y1), (x2, y2), (37, 99, 235), 2)
        cv2.putText(output, "Pessoa", (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (37, 99, 235), 2)

    for state in metrics.faces.states:
        x1, y1, x2, y2 = state.box
        color = (22, 163, 74) if state.direction == "front" else (234, 179, 8)
        if state.direction == "down" or state.eyes_closed:
            color = (220, 38, 38)
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
        label = state.direction
        if state.eyes_closed:
            label = "eyes closed"
        cv2.putText(output, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    _draw_panel(output, metrics, result)
    message = alerts.visible_message()
    if message:
        _draw_alert(output, message)
    return output


def _draw_panel(frame: np.ndarray, metrics: VisualMetrics, result: EngagementResult) -> None:
    panel_height = 132
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (430, panel_height), (15, 23, 42), -1)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)

    lines = [
        "CUPCAM - analise coletiva",
        f"Pessoas: {metrics.people.count} | Rostos: {metrics.faces.count}",
        f"Engajamento: {result.percentage:.1f}% | Tendencia: {result.trend}",
        f"Frente: {metrics.faces.front_count} | Lado: {metrics.faces.side_count} | Baixo: {metrics.faces.down_count}",
        f"Movimento: {metrics.movement_score:.2f} | Postura: {result.posture_attention:.1f}%",
    ]

    y = 26
    for index, line in enumerate(lines):
        color = (248, 250, 252) if index == 0 else (203, 213, 225)
        cv2.putText(frame, line, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.56, color, 1, cv2.LINE_AA)
        y += 24


def _draw_alert(frame: np.ndarray, message: str) -> None:
    height, width = frame.shape[:2]
    top = max(150, height - 86)
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, top), (width, height), (127, 29, 29), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
    cv2.putText(
        frame,
        message,
        (24, top + 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
