"""Transformacje układów współrzędnych."""

from __future__ import annotations

import numpy as np


def rtn_basis(position: np.ndarray, velocity: np.ndarray) -> np.ndarray:
    """Macierz obrotu ECI → RTN (wiersze: R, T, N)."""
    r_hat = position / np.linalg.norm(position)
    h = np.cross(position, velocity)
    n_hat = h / np.linalg.norm(h)
    t_hat = np.cross(n_hat, r_hat)
    return np.vstack([r_hat, t_hat, n_hat])


def eci_to_rtn(
    rel_position_eci: np.ndarray,
    rel_velocity_eci: np.ndarray,
    ref_position: np.ndarray,
    ref_velocity: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Konwersja wektora względnego ECI → RTN."""
    # TODO: pełna transformacja z pochodnymi bazowych wektorów RTN
    dcm = rtn_basis(ref_position, ref_velocity)
    return dcm @ rel_position_eci, dcm @ rel_velocity_eci
