"""Brute-force reference: put both satellites on their circular orbits, step the
common phase over one period, and refine the closest approach numerically.

Float64 NumPy, independent of the closed forms. Used only in tests.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize_scalar


def unit_position(raan: float, u: NDArray[np.float64], inc: float) -> NDArray[np.float64]:
    """Unit position vectors (len(u), 3) on a circular orbit; u = argument of latitude.

    r = cos u P + sin u Q,  P = (cos raan, sin raan, 0),
                            Q = (-sin raan cos inc, cos raan cos inc, sin inc)
    """
    u = np.asarray(u, dtype=np.float64)
    c_o, s_o, c_i, s_i = np.cos(raan), np.sin(raan), np.cos(inc), np.sin(inc)
    cu, su = np.cos(u), np.sin(u)
    return np.stack([c_o * cu - s_o * su * c_i, s_o * cu + c_o * su * c_i, su * s_i], axis=-1)


def _angle(
    t: NDArray[np.float64], raan1: float, m01: float, i1: float, raan2: float, m02: float, i2: float
) -> NDArray[np.float64]:
    r1 = unit_position(raan1, m01 + t, i1)
    r2 = unit_position(raan2, m02 + t, i2)
    # atan2(|r1 x r2|, r1 . r2) is accurate at every angle, unlike acos(r1 . r2)
    out: NDArray[np.float64] = np.arctan2(
        np.linalg.norm(np.cross(r1, r2), axis=-1), np.sum(r1 * r2, axis=-1)
    )
    return out


def min_separation_bruteforce(
    raan1: float,
    m01: float,
    i1: float,
    raan2: float,
    m02: float,
    i2: float,
    n_steps: int = 200_000,
) -> float:
    """Minimum geocentric angle between the two satellites over one period.

    Equal radius means equal angular rate, so one revolution of the common phase
    t covers every relative configuration. The grid finds the right dip (there
    are two per period, one per plane crossing); bounded Brent refines it.
    """
    t = np.linspace(0.0, 2.0 * np.pi, n_steps, endpoint=False)
    k = int(np.argmin(_angle(t, raan1, m01, i1, raan2, m02, i2)))
    h = 2.0 * np.pi / n_steps
    res = minimize_scalar(
        lambda s: float(_angle(np.array([s]), raan1, m01, i1, raan2, m02, i2)[0]),
        bounds=(t[k] - h, t[k] + h),
        method="bounded",
        options={"xatol": 1e-13},
    )
    return float(min(res.fun, _angle(t[k : k + 1], raan1, m01, i1, raan2, m02, i2)[0]))
