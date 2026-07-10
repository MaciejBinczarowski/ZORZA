"""Reprezentacja stanu satelity."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SpacecraftState:
    """Stan w układzie inercjalnym ECI [m, m/s]."""

    position: np.ndarray  # (3,)
    velocity: np.ndarray  # (3,)
    time: float = 0.0

    def as_vector(self) -> np.ndarray:
        return np.concatenate([self.position, self.velocity])

    @classmethod
    def from_vector(cls, vec: np.ndarray, time: float = 0.0) -> SpacecraftState:
        return cls(position=vec[:3], velocity=vec[3:], time=time)


@dataclass
class RelativeState:
    """Stan względny w układzie RTN względem orbity referencyjnej [m, m/s]."""

    radial: float
    along_track: float
    cross_track: float
    radial_vel: float
    along_track_vel: float
    cross_track_vel: float
    time: float = 0.0

    def as_vector(self) -> np.ndarray:
        return np.array([
            self.radial,
            self.along_track,
            self.cross_track,
            self.radial_vel,
            self.along_track_vel,
            self.cross_track_vel,
        ])

    @classmethod
    def from_vector(cls, vec: np.ndarray, time: float = 0.0) -> RelativeState:
        return cls(*vec, time=time)
