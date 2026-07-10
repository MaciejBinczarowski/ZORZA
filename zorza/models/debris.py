"""Modele śmieci kosmicznych i obserwacji optycznych."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from zorza.models.state import RelativeState


@dataclass
class DebrisObservation:
    """Surowy pomiar z modułu percepcji optycznej."""

    timestamp: float
    relative_position: np.ndarray  # (3,) RTN [m]
    position_covariance: np.ndarray  # (3, 3)
    debris_id: str = "unknown"


@dataclass
class DebrisObject:
    """Przewidywana trajektoria śmiecia w układzie względnym RTN."""

    debris_id: str
    predict_position: Callable[[float], np.ndarray]
    safe_radius: float
    position_uncertainty: float = 0.0

    @classmethod
    def from_observation(
        cls,
        obs: DebrisObservation,
        horizon_s: float,
        mean_motion: float,
        safe_radius: float,
        uncertainty_scale: float = 3.0,
    ) -> DebrisObject:
        """Buduje prosty model śmiecia z obserwacji (stała pozycja + margines)."""

        pos0 = obs.relative_position
        sigma = float(np.sqrt(np.trace(obs.position_covariance) / 3.0))
        inflated_radius = safe_radius + uncertainty_scale * sigma

        def predict(t: float) -> np.ndarray:
            # TODO: propagacja względna (CW / Yamanaka-Ankersen)
            _ = t
            return pos0.copy()

        _ = horizon_s, mean_motion
        return cls(
            debris_id=obs.debris_id,
            predict_position=predict,
            safe_radius=inflated_radius,
            position_uncertainty=sigma,
        )

    def position_at(self, t: float) -> np.ndarray:
        return self.predict_position(t)

    def violates(self, state: RelativeState, margin: float = 0.0) -> bool:
        rel_pos = state.as_vector()[:3]
        dist = np.linalg.norm(rel_pos - self.position_at(state.time))
        return dist < (self.safe_radius + margin)
