from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


Box = tuple[int, int, int, int]
FaceDirection = Literal["front", "side", "down", "unknown"]


@dataclass(slots=True)
class PeopleMetrics:
    count: int = 0
    boxes: list[Box] = field(default_factory=list)


@dataclass(slots=True)
class FaceState:
    box: Box
    direction: FaceDirection = "unknown"
    eyes_closed: bool = False


@dataclass(slots=True)
class FaceMetrics:
    count: int = 0
    states: list[FaceState] = field(default_factory=list)

    @property
    def front_count(self) -> int:
        return sum(1 for state in self.states if state.direction == "front")

    @property
    def side_count(self) -> int:
        return sum(1 for state in self.states if state.direction == "side")

    @property
    def down_count(self) -> int:
        return sum(1 for state in self.states if state.direction == "down")

    @property
    def eyes_closed_count(self) -> int:
        return sum(1 for state in self.states if state.eyes_closed)


@dataclass(slots=True)
class PoseMetrics:
    posture_score: float = 0.75
    turned_score: float = 0.0
    leaning: bool = False
    body_turned: bool = False


@dataclass(slots=True)
class VisualMetrics:
    people: PeopleMetrics
    faces: FaceMetrics
    pose: PoseMetrics
    movement_score: float
    abrupt_motion: bool
