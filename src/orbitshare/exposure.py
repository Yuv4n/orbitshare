"""Expected collisions of a drifting pair, integrated along its secular drift.

Two satellites with different inclinations have relative elements that move at
constant secular rates (`drift`), so their closed-form relative phase

    dF(t) = d_m0(t) - 2 phi(d_raan(t))

(see `separation.alpha_min_asin`) winds steadily through every value. The miss
distance at an encounter is d = R alpha, alpha = 2 asin(k |sin(dF / 2)|), and is
small only when dF passes through zero (mod 2 pi). Near such a crossing at time
t_c

    d(t) ~ s |t - t_c|,    s = R k |d(dF)/dt|.

Encounters recur every half revolution, so the expected number of collisions of
the pair is the sum of the Pc of each encounter. The encounter times relative to
the crossing are not known to the precision of the miss distance (a few seconds
of timing is a few tens of km along the track), so we take the expectation over
that timing, which replaces the sum over encounters by (2 / T) times the integral
of the Pc over time. With the isotropic small-disc Pc of `collision.pc_isotropic`
the integral across one crossing is Gaussian:

    E_crossing = (2 / T) * hbr^2 / (2 sigma^2) * sqrt(2 pi) sigma / s.

`expected_collisions` finds the crossings in a time window and adds them up. It
requires dF to move monotonically (the sign of d(dF)/dt must not change), which
holds when the phase rate dominates the node-driven term, as it does for the
inclinations used here; otherwise it raises.

The crossing formula needs the Pc kernel's duration, sigma / s, to be short against
the half period T / 2 between encounters (about 11 s against 2,900 s for sigma = 100 m
here); for a nearly head-on pair (k -> 0) it overstates the sum.

`tests/test_exposure.py` checks it against direct numerical integration of the
Pc over time for a single pair, and against `collision.phase_averaged_pc` for a
population with random phases.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import ArrayLike

from orbitshare.collision import orbital_period

Array = jax.Array


def _ab(i1: ArrayLike, i2: ArrayLike) -> tuple[Array, Array]:
    i1, i2 = jnp.asarray(i1), jnp.asarray(i2)
    return jnp.cos((i1 + i2) / 2.0), jnp.cos((i1 - i2) / 2.0)


def continuous_phase(d_raan: ArrayLike, d_m0: ArrayLike, i1: ArrayLike, i2: ArrayLike) -> Array:
    """dF = d_m0 - 2 phi, with phi continued smoothly across the branch of atan2.

    phi = atan2(-A sin h, B cos h) with h = d_raan / 2, A = cos((i1 + i2) / 2),
    B = cos((i1 - i2) / 2) > 0. For |h| < pi / 2, phi = -atan((A / B) tan h); the
    continuation past h = pi / 2 adds -sign(A) pi per half turn. Equal to the
    `alpha_min_asin` phase modulo 2 pi, which is all that sin(dF / 2) sees.
    """
    a, b = _ab(i1, i2)
    h = jnp.asarray(d_raan) / 2.0
    j = jnp.round(h / math.pi)
    phi = -jnp.arctan((a / b) * jnp.tan(h - math.pi * j)) - jnp.sign(a) * math.pi * j
    return jnp.asarray(d_m0) - 2.0 * phi


def phase_rate(d_raan: ArrayLike, w_raan: ArrayLike, w_u: ArrayLike, i1: ArrayLike, i2: ArrayLike) -> Array:
    """Rate of the relative phase dF, in rad/s.

    d(dF)/dt = w_u + w_raan A B / (B^2 cos^2 h + A^2 sin^2 h), with h = d_raan / 2, A = cos((i1 + i2) / 2)
    and B = cos((i1 - i2) / 2). `d_raan`, `i1`, `i2` in rad; `w_raan`, `w_u` (secular relative rates) in rad/s.
    Valid for equal-radius circular orbits at the node difference `d_raan`.
    """
    a, b = _ab(i1, i2)
    h = jnp.asarray(d_raan) / 2.0
    return jnp.asarray(w_u) + jnp.asarray(w_raan) * a * b / (b**2 * jnp.cos(h) ** 2 + a**2 * jnp.sin(h) ** 2)


def _check_monotone(w_raan: float, w_u: float, i1: float, i2: float) -> None:
    a, b = math.cos((i1 + i2) / 2.0), math.cos((i1 - i2) / 2.0)
    h = np.linspace(0.0, math.pi, 3601)
    rate = w_u + w_raan * a * b / (b**2 * np.cos(h) ** 2 + a**2 * np.sin(h) ** 2)
    if rate.min() <= 0.0 <= rate.max():
        raise ValueError("the relative phase does not move monotonically for these rates; crossings need a root scan")


def expected_collisions(
    d_raan0: ArrayLike,
    d_m0_0: ArrayLike,
    w_raan: float,
    w_u: float,
    i1: float,
    i2: float,
    radius: float,
    sigma: float,
    hbr: float,
    t_start: float,
    t_end: float,
) -> Array:
    """Expected collisions of each pair in [t_start, t_end] seconds, for pairs with relative
    elements (d_raan0, d_m0_0) at t = 0 drifting at (w_raan, w_u) rad/s. Isotropic small-disc
    Pc with combined position uncertainty `sigma` and hard-body radius `hbr` (metres)."""
    _check_monotone(w_raan, w_u, i1, i2)
    d_raan0, d_m00 = jnp.broadcast_arrays(jnp.asarray(d_raan0, dtype=float), jnp.asarray(d_m0_0, dtype=float))

    def f(t: Array, m: Array | float) -> Array:
        return continuous_phase(d_raan0 + w_raan * t, d_m00 + w_u * t, i1, i2) - 2.0 * math.pi * jnp.asarray(m)

    f0, f1 = f(jnp.asarray(t_start), 0.0), f(jnp.asarray(t_end), 0.0)
    lo_f, hi_f = jnp.minimum(f0, f1), jnp.maximum(f0, f1)
    m_first = jnp.ceil(lo_f / (2.0 * math.pi))
    n_max = int(jnp.max(jnp.floor(hi_f / (2.0 * math.pi)) - m_first)) + 1
    rising = bool(phase_rate(0.0, w_raan, w_u, i1, i2) > 0)

    period = orbital_period(radius)
    peak = hbr**2 / (2.0 * sigma**2)
    total = jnp.zeros(d_raan0.shape)
    for offset in range(max(n_max, 0)):
        m = m_first + offset
        valid = (2.0 * math.pi * m >= lo_f) & (2.0 * math.pi * m <= hi_f)
        a_t = jnp.full(d_raan0.shape, t_start, dtype=float)
        b_t = jnp.full(d_raan0.shape, t_end, dtype=float)
        for _ in range(64):  # bisection on a monotone function
            mid = 0.5 * (a_t + b_t)
            below = f(mid, m) < 0.0
            go_right = below if rising else ~below
            a_t = jnp.where(go_right, mid, a_t)
            b_t = jnp.where(go_right, b_t, mid)
        t_c = 0.5 * (a_t + b_t)
        h = (d_raan0 + w_raan * t_c) / 2.0
        a, b = _ab(i1, i2)
        k = jnp.minimum(jnp.sqrt((b * jnp.cos(h)) ** 2 + (a * jnp.sin(h)) ** 2), 1.0)
        slope = radius * k * jnp.abs(phase_rate(d_raan0 + w_raan * t_c, w_raan, w_u, i1, i2))
        crossing = (2.0 / period) * peak * math.sqrt(2.0 * math.pi) * sigma / slope
        total = total + jnp.where(valid, crossing, 0.0)
    return total
