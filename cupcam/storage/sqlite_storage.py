from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from typing import Iterable

from cupcam.alerts.alert_manager import Alert
from cupcam.detection.models import VisualMetrics
from cupcam.engagement.calculator import EngagementResult


class SQLiteStorage:
    """Stores only collective, aggregated classroom metrics."""

    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.database_path)
        self.connection.row_factory = sqlite3.Row
        self._create_schema()

    def _create_schema(self) -> None:
        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                started_at REAL NOT NULL,
                ended_at REAL,
                notes TEXT
            );

            CREATE TABLE IF NOT EXISTS metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER NOT NULL,
                captured_at REAL NOT NULL,
                engagement REAL NOT NULL,
                baseline REAL NOT NULL,
                people_count INTEGER NOT NULL,
                face_count INTEGER NOT NULL,
                front_faces INTEGER NOT NULL,
                side_faces INTEGER NOT NULL,
                down_faces INTEGER NOT NULL,
                eyes_closed_count INTEGER NOT NULL,
                movement_score REAL NOT NULL,
                posture_score REAL NOT NULL,
                trend TEXT NOT NULL,
                FOREIGN KEY(session_id) REFERENCES sessions(id)
            );

            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER NOT NULL,
                created_at REAL NOT NULL,
                message TEXT NOT NULL,
                engagement REAL NOT NULL,
                baseline REAL NOT NULL,
                FOREIGN KEY(session_id) REFERENCES sessions(id)
            );

            CREATE TABLE IF NOT EXISTS insights (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER NOT NULL,
                created_at REAL NOT NULL,
                message TEXT NOT NULL,
                FOREIGN KEY(session_id) REFERENCES sessions(id)
            );
            """
        )
        self.connection.commit()

    def create_session(self) -> int:
        cursor = self.connection.execute(
            "INSERT INTO sessions (started_at, notes) VALUES (?, ?)",
            (time.time(), "CUPCAM MVP - dados agregados apenas"),
        )
        self.connection.commit()
        return int(cursor.lastrowid)

    def finish_session(self, session_id: int) -> None:
        self.connection.execute(
            "UPDATE sessions SET ended_at = ? WHERE id = ?",
            (time.time(), session_id),
        )
        self.connection.commit()

    def save_metric(
        self,
        session_id: int,
        metrics: VisualMetrics,
        result: EngagementResult,
    ) -> None:
        self.connection.execute(
            """
            INSERT INTO metrics (
                session_id, captured_at, engagement, baseline, people_count, face_count,
                front_faces, side_faces, down_faces, eyes_closed_count, movement_score,
                posture_score, trend
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                session_id,
                time.time(),
                result.percentage,
                result.baseline,
                metrics.people.count,
                metrics.faces.count,
                metrics.faces.front_count,
                metrics.faces.side_count,
                metrics.faces.down_count,
                metrics.faces.eyes_closed_count,
                metrics.movement_score,
                metrics.pose.posture_score,
                result.trend,
            ),
        )
        self.connection.commit()

    def save_alert(self, session_id: int, alert: Alert) -> None:
        self.connection.execute(
            """
            INSERT INTO alerts (session_id, created_at, message, engagement, baseline)
            VALUES (?, ?, ?, ?, ?)
            """,
            (session_id, alert.timestamp, alert.message, alert.engagement, alert.baseline),
        )
        self.connection.commit()

    def save_insights(self, session_id: int, insights: Iterable[str]) -> None:
        self.connection.executemany(
            "INSERT INTO insights (session_id, created_at, message) VALUES (?, ?, ?)",
            [(session_id, time.time(), insight) for insight in insights],
        )
        self.connection.commit()

    def get_metrics(self, session_id: int) -> list[sqlite3.Row]:
        cursor = self.connection.execute(
            "SELECT * FROM metrics WHERE session_id = ? ORDER BY captured_at ASC",
            (session_id,),
        )
        return list(cursor.fetchall())

    def get_alerts(self, session_id: int) -> list[sqlite3.Row]:
        cursor = self.connection.execute(
            "SELECT * FROM alerts WHERE session_id = ? ORDER BY created_at ASC",
            (session_id,),
        )
        return list(cursor.fetchall())

    def close(self) -> None:
        self.connection.close()
