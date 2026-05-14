from __future__ import annotations

from pathlib import Path
from sqlite3 import Row

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


class EngagementPlotter:
    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def create(self, session_id: int, metrics: list[Row], alerts: list[Row]) -> Path | None:
        if not metrics:
            return None

        start = float(metrics[0]["captured_at"])
        minutes = [(float(row["captured_at"]) - start) / 60.0 for row in metrics]
        engagement = [float(row["engagement"]) for row in metrics]
        baseline = [float(row["baseline"]) for row in metrics]

        plt.figure(figsize=(11, 5))
        plt.plot(minutes, engagement, label="Engajamento estimado", color="#2563eb", linewidth=2)
        plt.plot(minutes, baseline, label="Referencia da aula", color="#64748b", linestyle="--")

        for alert in alerts:
            minute = (float(alert["created_at"]) - start) / 60.0
            plt.axvline(minute, color="#dc2626", linestyle=":", alpha=0.75)

        plt.title("CUPCAM - linha do tempo de engajamento coletivo")
        plt.xlabel("Minutos de aula")
        plt.ylabel("Engajamento estimado (%)")
        plt.ylim(0, 100)
        plt.grid(True, alpha=0.25)
        plt.legend()
        plt.tight_layout()

        path = self.output_dir / f"session_{session_id}_engagement.png"
        plt.savefig(path)
        plt.close()
        return path
