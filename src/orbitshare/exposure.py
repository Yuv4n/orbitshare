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
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import ArrayLike

from orbitshare import encounter
from orbitshare import shortperiod as sp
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


class Crossing(NamedTuple):
    """One crossing (dF a multiple of 2 pi) of every pair: time (s), whether it falls in the window,
    the factor k of the half-angle form there and the rate (m/s) at which the miss distance grows."""

    time: Array
    valid: Array
    k: Array
    slope: Array


def crossings(
    d_raan0: ArrayLike,
    d_m0_0: ArrayLike,
    w_raan: float,
    w_u: float,
    i1: float,
    i2: float,
    radius: float,
    t_start: float,
    t_end: float,
) -> list[Crossing]:
    """The crossings of each pair in [t_start, t_end] seconds, one `Crossing` per crossing index (a pair
    has at most as many as the phase winds through in the window, one or two for weeks of drift)."""
    _check_monotone(w_raan, w_u, i1, i2)
    d_raan0, d_m00 = jnp.broadcast_arrays(jnp.asarray(d_raan0, dtype=float), jnp.asarray(d_m0_0, dtype=float))

    def f(t: Array, m: Array | float) -> Array:
        return continuous_phase(d_raan0 + w_raan * t, d_m00 + w_u * t, i1, i2) - 2.0 * math.pi * jnp.asarray(m)

    f0, f1 = f(jnp.asarray(t_start), 0.0), f(jnp.asarray(t_end), 0.0)
    lo_f, hi_f = jnp.minimum(f0, f1), jnp.maximum(f0, f1)
    m_first = jnp.ceil(lo_f / (2.0 * math.pi))
    n_max = int(jnp.max(jnp.floor(hi_f / (2.0 * math.pi)) - m_first)) + 1
    rising = bool(phase_rate(0.0, w_raan, w_u, i1, i2) > 0)
    out = []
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
        out.append(Crossing(t_c, valid, k, slope))
    return out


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
    period = orbital_period(radius)
    peak = hbr**2 / (2.0 * sigma**2)
    total = jnp.zeros(jnp.broadcast_arrays(jnp.asarray(d_raan0), jnp.asarray(d_m0_0))[0].shape)
    for c in crossings(d_raan0, d_m0_0, w_raan, w_u, i1, i2, radius, t_start, t_end):
        crossing = (2.0 / period) * peak * math.sqrt(2.0 * math.pi) * sigma / c.slope
        total = total + jnp.where(c.valid, crossing, 0.0)
    return total


def expected_collisions_displaced(
    mean1: sp.Mean,
    mean2: sp.Mean,
    sigma: float,
    hbr: float,
    t_start: float,
    t_end: float,
) -> Array:
    """`expected_collisions` with the short-period displacement of `shortperiod` included.

    `mean1` (shape (n, 1)) and `mean2` (shape (1, N)) are the mean elements at t = 0 of two populations,
    each at one inclination. At each crossing the mean miss vector is zero; the displacement of the two
    satellites at the encounter point leaves an offset b in the encounter plane. The mean miss vector
    grows along the unit vector e (found by perturbing the phase); the closest approach of the pair
    is then d0 = |b - (b . e) e| and the integral across the crossing carries a factor exp(-d0^2 / 2 sigma^2).
    The two encounters per revolution have their own offsets and each occurs once per revolution.
    """
    inc1, inc2 = float(mean1.inc.reshape(-1)[0]), float(mean2.inc.reshape(-1)[0])
    radius = float(jnp.mean(mean1.a))
    rate1 = (-1.5 * sp.mean_motion_array(mean1.a) * sp.epsilon(mean1.a) * jnp.cos(mean1.inc), sp.u_rate(mean1))
    rate2 = (-1.5 * sp.mean_motion_array(mean2.a) * sp.epsilon(mean2.a) * jnp.cos(mean2.inc), sp.u_rate(mean2))
    w_raan, w_u = (
        float(rate1[0].reshape(-1)[0] - rate2[0].reshape(-1)[0]),
        float(rate1[1].reshape(-1)[0] - rate2[1].reshape(-1)[0]),
    )
    spread = max(float(jnp.ptp(rate1[1])), float(jnp.ptp(rate2[1])))
    if spread > 0.02 * abs(w_u):
        raise ValueError(
            "mean semi-major axes differ between satellites of one population, so the relative drift is not "
            "uniform; inject with a common mean semi-major axis (shortperiod.from_osculating_circular)"
        )
    d_raan0 = mean1.raan - mean2.raan
    d_m00 = mean1.u - mean2.u
    period = orbital_period(radius)
    peak = hbr**2 / (2.0 * sigma**2)
    total = jnp.zeros(jnp.broadcast_arrays(d_raan0, d_m00)[0].shape)
    for c in crossings(d_raan0, d_m00, w_raan, w_u, inc1, inc2, radius, t_start, t_end):
        at1 = sp.broadcast(sp.advance(mean1, c.time), c.time.shape)
        at2 = sp.broadcast(sp.advance(mean2, c.time), c.time.shape)
        perturbed = at2._replace(u=at2.u + 1e-4)
        for branch in (0, 1):
            _, offset = encounter.true_miss(at1, at2, branch=branch, corrected=True)
            _, direction = encounter.true_miss(at1, perturbed, branch=branch, corrected=False)
            e = direction / jnp.maximum(jnp.linalg.norm(direction, axis=-1, keepdims=True), 1e-300)
            perpendicular = offset - jnp.sum(offset * e, -1, keepdims=True) * e
            d0 = jnp.linalg.norm(perpendicular, axis=-1)
            crossing = (1.0 / period) * peak * math.sqrt(2.0 * math.pi) * sigma / c.slope
            total = total + jnp.where(c.valid, crossing * jnp.exp(-(d0**2) / (2.0 * sigma**2)), 0.0)
    return total
