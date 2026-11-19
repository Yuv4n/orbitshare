"""Brute-force reference: propagate two circular Keplerian orbits and take the
minimum distance on a fine time grid. Float64 NumPy, deliberately independent
of the closed forms. Used only in tests.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def unit_position(raan: float, u: NDArray[np.float64], inc: float) -> NDArray[np.float64]:
    """Unit position vectors (len(u), 3) on a circular orbit, u = argument of latitude.

    r = R3(-raan) R1(-inc) [cos u, sin u, 0]
    """
    raise NotImplementedError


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

    Equal radius means equal mean motion, so one period of the common phase
    covers every relative configuration. Sample u = m0 + t on [0, 2*pi).
    Refine the grid minimum (e.g. scipy.optimize.minimize_scalar on a bracket)
    so the oracle error is far below the tolerance used in tests.
    """
    raise NotImplementedError
