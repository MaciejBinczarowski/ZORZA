"""Korytarz orbitalny i strefy wykluczenia (analog drivable corridor)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from zorza.models.debris import DebrisObject
from zorza.models.state import RelativeState


@dataclass
class OrbitalCorridor:
    """Tuba wokół orbity referencyjnej w układzie RTN."""

    radial_tol: float = 500.0       # m
    along_track_tol: float = 2000.0  # m
    cross_track_tol: float = 500.0   # m

    def contains(self, state: RelativeState) -> bool:
        return (
            abs(state.radial) <= self.radial_tol
            and abs(state.along_track) <= self.along_track_tol
            and abs(state.cross_track) <= self.cross_track_tol
        )

    def violation_vector(self, state: RelativeState) -> np.ndarray:
        """Naruszenie granic korytarza (0 = OK)."""
        return np.array([
            max(0.0, abs(state.radial) - self.radial_tol),
            max(0.0, abs(state.along_track) - self.along_track_tol),
            max(0.0, abs(state.cross_track) - self.cross_track_tol),
        ])


@dataclass
class KeepOutZone:
    """Strefa wykluczenia wokół śmiecia."""

    debris: DebrisObject

    def clearance(self, state: RelativeState) -> float:
        dist = np.linalg.norm(
            state.as_vector()[:3] - self.debris.position_at(state.time)
        )
        return dist - self.debris.safe_radius

    def is_safe(self, state: RelativeState, margin: float = 0.0) -> bool:
        return self.clearance(state) >= margin
