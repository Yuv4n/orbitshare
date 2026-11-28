"""Encounter geometry of two near-circular orbits, with and without the short-period correction.

For two circular orbits of one radius with the same angular rate the closest approach recurs twice per
revolution (`collision.encounters`). With r_k(psi) = cos(psi) P_k + sin(psi) Q_k, where P_k is the unit
position and Q_k the unit along-track direction of satellite k and psi the angle both have advanced,

    cos(theta(psi)) = (a + d) / 2 + ((a - d) / 2) cos 2 psi + ((b + c) / 2) sin 2 psi,

with a = P1.P2, b = Q1.P2, c = P1.Q2, d = Q1.Q2 (the same dot products as `separation`). The angle between
the satellites is least at 2 psi = atan2((b + c) / 2, (a - d) / 2) and again half a revolution later.
`mean_encounter` returns psi and the direction of the relative velocity there; the miss vector is
perpendicular to it, so it lies in the encounter plane of `collision`.

`true_miss` replaces the mean positions by those of `shortperiod.position` (mean elements, mean
eccentricity vector and first-order short-period terms) at that instant and projects the difference
onto the encounter plane. Its length is the miss distance the corrected model predicts.
"""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array

from orbitshare import shortperiod as sp


def _unit(v: Array) -> Array:
    return v / jnp.maximum(jnp.linalg.norm(v, axis=-1, keepdims=True), 1e-300)


def mean_encounter(mean1: sp.Mean, mean2: sp.Mean, branch: int = 0) -> tuple[Array, Array]:
    """(psi, v_hat): the angle (rad) both satellites advance to their closest approach, and the unit
    direction of their relative velocity then. `branch` 0 or 1 selects one of the two encounters per
    revolution. The elements are taken as frozen circular orbits at the epoch of the `Mean` arguments."""
    p1, q1, _ = sp.frame(mean1.raan, mean1.u, mean1.inc)
    p2, q2, _ = sp.frame(mean2.raan, mean2.u, mean2.inc)
    a, b = jnp.sum(p1 * p2, -1), jnp.sum(q1 * p2, -1)
    c, d = jnp.sum(p1 * q2, -1), jnp.sum(q1 * q2, -1)
    psi = 0.5 * jnp.arctan2((b + c) / 2.0, (a - d) / 2.0) + branch * jnp.pi
    cp, sn = jnp.cos(psi)[..., None], jnp.sin(psi)[..., None]
    v1 = -sn * p1 + cp * q1
    v2 = -sn * p2 + cp * q2
    return psi, _unit(v2 - v1)


def true_miss(mean1: sp.Mean, mean2: sp.Mean, branch: int = 0, corrected: bool = True) -> tuple[Array, Array]:
    """(miss, miss_vector): distance (m) and 3-vector (m, in the encounter plane) of the closest
    approach of two satellites, `branch` selecting the encounter.

    With `corrected` False both satellites are circular orbits of their mean radius (the model of
    `separation`); with True the displacement of `shortperiod` (mean radius offset, eccentricity vector and
    short-period terms) at the encounter point is added to each. The frozen mean orbits are kept, so the
    uncorrected value equals the closed form.
    """
    psi, v_hat = mean_encounter(mean1, mean2, branch)
    # Frozen mean orbits (the model of `separation`): both satellites advance psi in argument of latitude.
    r1, _, _ = sp.frame(mean1.raan, mean1.u + psi, mean1.inc)
    r2, _, _ = sp.frame(mean2.raan, mean2.u + psi, mean2.inc)
    diff = mean2.a[..., None] * r2 - mean1.a[..., None] * r1
    if corrected:
        # The displacement at the encounter point: each satellite's corrected position minus the circle it
        # displaces from, with the eccentricity vector advanced to that instant (apsidal rotation).
        for sign, mean in ((-1.0, mean1), (1.0, mean2)):
            moved = sp.advance(mean, psi / sp.u_rate(mean))
            r_moved, _, _ = sp.frame(moved.raan, moved.u, moved.inc)
            diff = diff + sign * (sp.position(moved) - moved.a[..., None] * r_moved)
    miss_vec = diff - jnp.sum(diff * v_hat, -1, keepdims=True) * v_hat
    return jnp.linalg.norm(miss_vec, axis=-1), miss_vec
