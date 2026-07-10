"""Funkcje kosztu trajektorii."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from zorza.models.state import RelativeState


@dataclass
class CostWeights:
    fuel: float = 1.0
    orbit_maintenance: float = 0.5
    control_smoothness: float = 0.1


class TrajectoryCost:
    """Koszt: paliwo + utrzymanie orbity + płynność sterowania."""

    def __init__(self, weights: CostWeights | None = None) -> None:
        self.weights = weights or CostWeights()

    def fuel_cost(self, controls: np.ndarray) -> float:
        return float(np.sum(np.linalg.norm(controls, axis=1) ** 2))

    def orbit_maintenance_cost(self, states: np.ndarray) -> float:
        positions = states[:, :3]
        return float(np.sum(np.linalg.norm(positions, axis=1) ** 2))

    def smoothness_cost(self, controls: np.ndarray) -> float:
        if len(controls) < 2:
            return 0.0
        diffs = np.diff(controls, axis=0)
        return float(np.sum(np.linalg.norm(diffs, axis=1) ** 2))

    def total(
        self,
        states: np.ndarray,
        controls: np.ndarray,
    ) -> float:
        w = self.weights
        return (
            w.fuel * self.fuel_cost(controls)
            + w.orbit_maintenance * self.orbit_maintenance_cost(states)
            + w.control_smoothness * self.smoothness_cost(controls)
        )

    @staticmethod
    def huber(x: float, delta: float = 1.0) -> float:
        """Huber loss — analog z pracy Zhang et al."""
        ax = abs(x)
        if ax <= delta:
            return 0.5 * x ** 2
        return delta * (ax - 0.5 * delta)

    def orbit_maintenance_huber(
        self,
        state: RelativeState,
        delta: float = 100.0,
    ) -> float:
        pos = state.as_vector()[:3]
        return sum(self.huber(c, delta) for c in pos)
