"""Secular J2 rates for near-circular orbits (mean elements).

Derivation: average the J2 disturbing function over one orbit,
    R_bar = mu J2 R^2 / (2 a^3 (1 - e^2)^(3/2)) * (1 - 3/2 sin^2 i),
and apply Lagrange's planetary equations. Standard results, e.g. Vallado,
"Fundamentals of Astrodynamics and Applications", section on secular J2 effects.
"""

from __future__ import annotations

import math

from orbitshare.constants import J2, MU_EARTH, R_EARTH


def mean_motion(a: float) -> float:
    """Keplerian mean motion n = sqrt(mu / a^3) in rad/s, for a semi-major axis `a` in metres."""
    return math.sqrt(MU_EARTH / a**3)


def nodal_rate(a: float, inc: float, e: float = 0.0) -> float:
    """Secular RAAN rate (rad/s):  dOmega/dt = -(3/2) n J2 (R / p)^2 cos i,  p = a (1 - e^2).

    `a` (m) is the semi-major axis, `inc` (rad) the inclination. First order in J2, mean elements, small e.
    """
    p = a * (1.0 - e**2)
    return -1.5 * mean_motion(a) * J2 * (R_EARTH / p) ** 2 * math.cos(inc)


def argument_of_latitude_rate(a: float, inc: float, e: float = 0.0) -> float:
    """Rate (rad/s) of u = omega + M under J2, circular orbits.

    domega/dt = (3/4) n J2 (R/p)^2 (5 cos^2 i - 1)
    dM/dt     = n + (3/4) n J2 (R/p)^2 sqrt(1 - e^2) (3 cos^2 i - 1)
    so for e = 0:  du/dt = n [1 + (3/2) J2 (R/a)^2 (4 cos^2 i - 1)].
    """
    if e != 0.0:
        raise ValueError("argument_of_latitude_rate is implemented for circular orbits only")
    n = mean_motion(a)
    return n * (1.0 + 1.5 * J2 * (R_EARTH / a) ** 2 * (4.0 * math.cos(inc) ** 2 - 1.0))


def relative_drift(a: float, inc1: float, inc2: float) -> tuple[float, float]:
    """(d_raan_rate, d_u_rate) in rad/s of an orbit at inclination `inc1` relative to one at `inc2`, both circular with
    semi-major axis `a` (m) and inclinations in rad. First order in J2, mean elements."""
    return (
        nodal_rate(a, inc1) - nodal_rate(a, inc2),
        argument_of_latitude_rate(a, inc1) - argument_of_latitude_rate(a, inc2),
    )
