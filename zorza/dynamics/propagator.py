"""Propagacja orbity referencyjnej i satelity."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from zorza.dynamics.relative import ClohessyWiltshireModel
from zorza.models.state import RelativeState, SpacecraftState


@dataclass
class PropagationConfig:
    mean_motion: float  # rad/s
    dt: float = 1.0


class OrbitalPropagator:
    """Propagator względny; miejsce na pełny model (J2, drag, SRP)."""

    def __init__(self, config: PropagationConfig) -> None:
        self.config = config
        self._cw = ClohessyWiltshireModel(config.mean_motion)

    def step_relative(
        self,
        state: RelativeState,
        control: np.ndarray,
        dt: float | None = None,
    ) -> RelativeState:
        dt = self.config.dt if dt is None else dt
        x_next = self._cw.propagate(state.as_vector(), control, dt)
        return RelativeState.from_vector(x_next, time=state.time + dt)

    def step_inertial(
        self,
        state: SpacecraftState,
        acceleration: np.ndarray,
        dt: float,
    ) -> SpacecraftState:
        # TODO: dwójciało + zaburzenia
        pos = state.position + state.velocity * dt + 0.5 * acceleration * dt ** 2
        vel = state.velocity + acceleration * dt
        return SpacecraftState(position=pos, velocity=vel, time=state.time + dt)
