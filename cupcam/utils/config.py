from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class AppConfig:
    camera_index: int = 0
    camera_width: int = 1280
    camera_height: int = 720
    yolo_model: str = "yolov8n.pt"
    detection_interval_frames: int = 3
    metric_interval_seconds: float = 1.0
    database_path: Path = Path("cupcam/database/cupcam.sqlite")
    assets_dir: Path = Path("cupcam/assets")
