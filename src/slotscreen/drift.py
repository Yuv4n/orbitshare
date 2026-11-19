"""Secular J2 rates for near-circular orbits."""

from __future__ import annotations

from slotscreen.constants import J2, MU_EARTH, R_EARTH


def nodal_rate(a: float, inc: float, e: float = 0.0) -> float:
    """RAAN rate (rad/s) from J2:

        dOmega/dt = -(3/2) n J2 (R / (a (1 - e^2)))^2 cos i,   n = sqrt(mu / a^3)

    Constants are imported above for you to use.
    """
    _ = (J2, MU_EARTH, R_EARTH)
    raise NotImplementedError


def argument_of_latitude_rate(a: float, inc: float, e: float = 0.0) -> float:
    """Rate (rad/s) of u = omega + M under J2, including the mean-motion correction.

    Derive from the standard secular rates of omega and M; cite your source
    in the docstring once written. Needed for the d_u comparison in Experiment B.
    """
    raise NotImplementedError


def relative_drift(a: float, inc1: float, inc2: float) -> tuple[float, float]:
    """(d_raan_rate, d_u_rate) between two inclinations on the same shell, rad/s."""
    return (
        nodal_rate(a, inc1) - nodal_rate(a, inc2),
        argument_of_latitude_rate(a, inc1) - argument_of_latitude_rate(a, inc2),
    )
