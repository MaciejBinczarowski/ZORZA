"""Równania Clohessy-Wiltshire dla ruchu względnego w RTN."""

from __future__ import annotations

import numpy as np


class ClohessyWiltshireModel:
    """Linearyzowany model ruchu względnego na orbicie kołowej."""

    def __init__(self, mean_motion: float) -> None:
        self.n = mean_motion

    def state_transition(self, dt: float) -> np.ndarray:
        """Macierz przejścia 6x6 dla propagacji stanu względnego."""
        n, t = self.n, dt
        c, s = np.cos(n * t), np.sin(n * t)

        phi = np.zeros((6, 6))
        phi[0, 0] = 4 - 3 * c
        phi[0, 3] = s / n
        phi[0, 4] = 2 * (1 - c) / n

        phi[1, 0] = 6 * (s - n * t)
        phi[1, 1] = 1
        phi[1, 3] = 2 * (c - 1) / n
        phi[1, 4] = (4 * s - 3 * n * t) / n

        phi[2, 2] = c
        phi[2, 5] = s / n

        phi[3, 0] = 3 * n * s
        phi[3, 3] = c
        phi[3, 4] = 2 * s

        phi[4, 0] = 6 * n * (c - 1)
        phi[4, 3] = -2 * s
        phi[4, 4] = 4 * c - 3

        phi[5, 2] = -n * s
        phi[5, 5] = c

        return phi

    def control_matrix(self, dt: float) -> np.ndarray:
        """Wpływ ciągłego sterowania (przyspieszenie RTN) na stan końcowy."""
        # Uproszczony model: podwójna integracja per oś
        gamma = np.zeros((6, 3))
        gamma[0, 0] = 0.5 * dt ** 2
        gamma[1, 1] = 0.5 * dt ** 2
        gamma[2, 2] = 0.5 * dt ** 2
        gamma[3, 0] = dt
        gamma[4, 1] = dt
        gamma[5, 2] = dt
        return gamma

    def propagate(self, state: np.ndarray, control: np.ndarray, dt: float) -> np.ndarray:
        phi = self.state_transition(dt)
        gamma = self.control_matrix(dt)
        return phi @ state + gamma @ control
