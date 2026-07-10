"""Wynik planowania trajektorii."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from zorza.models.state import RelativeState


@dataclass
class TrajectoryNode:
    time: float
    state: RelativeState
    control: np.ndarray  # thrust lub impuls Δv [m/s^2] lub [m/s]


@dataclass
class TrajectoryPlan:
    nodes: list[TrajectoryNode] = field(default_factory=list)
    success: bool = False
    total_delta_v: float = 0.0
    message: str = ""

    @property
    def duration(self) -> float:
        if not self.nodes:
            return 0.0
        return self.nodes[-1].time - self.nodes[0].time

    def states_array(self) -> np.ndarray:
        return np.array([n.state.as_vector() for n in self.nodes])

    def controls_array(self) -> np.ndarray:
        return np.array([n.control for n in self.nodes])
