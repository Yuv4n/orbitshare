"""Time-aware insertion: place satellites so that their first conjunction with an
existing operator is as late as possible.

Greedy maximin (`rules.greedy_maximin`) maximises the separation *now*. Between
two inclinations that separation is consumed by secular J2 drift (`drift`): the
relative node and phase of every cross pair move at constant rates, so the pair's
closed-form minimum separation, evaluated along that line, sweeps through every
value and reaches the threshold after a time that depends on where the pair
starts. This module computes that time and uses it as the objective.

Model. A candidate satellite c (inclination i) and a background satellite j
(inclination i_j), both at the shell radius, have relative elements

    d_raan(t) = d_raan(0) + w_raan t,    d_m0(t) = d_m0(0) + w_u t,

with (w_raan, w_u) = `drift.relative_drift(a, i, i_j)`. The pair is in conjunction
at time t when `separation.alpha_min_asin` of those elements is below the
threshold angle. `first_conjunction_times` returns, per candidate, the first grid
time at which any background satellite is.

What this is and is not. The closed form is a lower bound on the separation at
every encounter of the frozen pair, so "no hit before t" means no conjunction can
have occurred before t in the mean-element model. Two things move the real
first-conjunction time: the model ignores J2 short-period terms (a few km in
radius), and a pair that is below threshold on the grid may or may not have an
encounter inside the window. experiments/exp_d_time_aware.py compares the
prediction with cascade.

Resolution. The grid step is chosen so that a pair crossing the threshold band
cannot step over it: the band is at least 2 * threshold_angle wide in the relative
phase dF, and dF moves at most `max_phase_rate` per second.
"""

from __future__ import annotations

import math
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

from orbitshare.drift import relative_drift
from orbitshare.rules import _pool
from orbitshare.separation import alpha_min_asin

Array = jax.Array


def relative_rates(
    radius: float, inc: float, background_inc: NDArray[np.floating]
) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
    """Per background satellite, the secular rates (w_raan, w_u) in rad/s of a satellite at
    inclination `inc` relative to it, both at `radius`. Computed from `drift.relative_drift`
    once per distinct background inclination."""
    background_inc = np.asarray(background_inc, dtype=float)
    w_raan = np.empty_like(background_inc)
    w_u = np.empty_like(background_inc)
    for value in np.unique(background_inc):
        rate = relative_drift(radius, inc, float(value))
        mask = background_inc == value
        w_raan[mask], w_u[mask] = rate
    return w_raan, w_u


def max_phase_rate(w_raan: float, w_u: float, i1: float, i2: float) -> float:
    """Largest |d(dF)/dt| (rad/s) along a drifting pair, dF = d_m0 - 2 phi(d_raan).

    With A = cos((i1 + i2) / 2), B = cos((i1 - i2) / 2) and h = d_raan / 2,
        d(dF)/dt = w_u + w_raan A B / (B^2 cos^2 h + A^2 sin^2 h),
    evaluated over one period of h.
    """
    a, b = math.cos((i1 + i2) / 2.0), math.cos((i1 - i2) / 2.0)
    h = np.linspace(0.0, math.pi, 3601)
    rate = w_u + w_raan * a * b / (b**2 * np.cos(h) ** 2 + a**2 * np.sin(h) ** 2)
    return float(np.max(np.abs(rate)))


def time_step(radius: float, inc: float, background_inc: NDArray[np.floating], threshold_angle: float) -> float:
    """Largest grid step (s) that cannot step over the threshold band: the band is at least
    `threshold_angle` wide in dF on each side of zero, and dF moves at most `max_phase_rate`."""
    background_inc = np.asarray(background_inc, dtype=float)
    w_raan, w_u = relative_rates(radius, inc, background_inc)
    rate = max(
        max_phase_rate(wr, wu, inc, bi)
        for wr, wu, bi in {(float(a), float(b), float(c)) for a, b, c in zip(w_raan, w_u, background_inc, strict=True)}
    )
    return threshold_angle / rate


@partial(jax.jit, static_argnames=("steps",))
def _first_hit_step(
    cand_raan: Array,
    cand_m0: Array,
    inc: Array,
    bg_raan: Array,
    bg_m0: Array,
    bg_inc: Array,
    w_raan: Array,
    w_u: Array,
    threshold_angle: Array,
    dt: Array,
    t_start: Array,
    steps: int,
) -> Array:
    """(n_blocks, block) int32: first step in [0, steps) at which a candidate is within
    the threshold of any background satellite, else `steps`."""

    def block(args: tuple[Array, Array]) -> Array:
        raan_b, m0_b = args

        def step(first: Array, n: Array) -> tuple[Array, None]:
            t = t_start + n * dt
            a = alpha_min_asin(
                raan_b[:, None] - bg_raan[None, :] + w_raan[None, :] * t,
                m0_b[:, None] - bg_m0[None, :] + w_u[None, :] * t,
                inc,
                bg_inc[None, :],
            )
            hit = jnp.min(a, axis=1, initial=jnp.inf) < threshold_angle
            return jnp.where((first == steps) & hit, n, first).astype(jnp.int32), None

        first, _ = jax.lax.scan(step, jnp.full(raan_b.shape, steps, dtype=jnp.int32), jnp.arange(steps))
        return first

    out: Array = jax.lax.map(block, (cand_raan, cand_m0))
    return out


def first_conjunction_times(
    cand_raan: Array,
    cand_m0: Array,
    inc: float,
    bg_raan: Array,
    bg_m0: Array,
    bg_inc: Array,
    radius: float,
    threshold_angle: float,
    horizon: float,
    dt: float | None = None,
    block: int = 1024,
    chunk: int = 8,
) -> NDArray[np.floating]:
    """Seconds until each candidate first comes within `threshold_angle` of any background
    satellite along the secular drift, on a grid of step `dt` (None: the largest step that
    cannot skip the threshold band). `horizon` (s) if it never does within the horizon.

    Candidates that have been hit are dropped from later chunks, so the cost is roughly
    proportional to the total survival time, not to n_candidates x horizon.
    """
    n = int(cand_raan.shape[0])
    if int(bg_raan.shape[0]) == 0:
        return np.full(n, horizon)
    bg_inc_np = np.asarray(bg_inc, dtype=float)
    w_raan, w_u = relative_rates(radius, inc, bg_inc_np)
    if dt is None:
        dt = time_step(radius, inc, bg_inc_np, threshold_angle)
    total_steps = max(1, math.ceil(horizon / dt))
    n_chunks = math.ceil(total_steps / chunk)

    tau = np.full(n, horizon)
    alive = np.arange(n)
    raan_np, m0_np = np.asarray(cand_raan), np.asarray(cand_m0)
    consts = (
        jnp.asarray(inc),
        bg_raan,
        bg_m0,
        jnp.asarray(bg_inc_np),
        jnp.asarray(w_raan),
        jnp.asarray(w_u),
        jnp.asarray(threshold_angle),
        jnp.asarray(dt),
    )
    for c in range(n_chunks):
        if alive.size == 0:
            break
        n_blocks = max(1, 1 << math.ceil(math.log2(max(1, math.ceil(alive.size / block)))))  # power of two
        pad = n_blocks * block - alive.size
        index = np.concatenate([alive, np.zeros(pad, dtype=alive.dtype)])
        first = np.asarray(
            _first_hit_step(
                jnp.asarray(raan_np[index].reshape(n_blocks, block)),
                jnp.asarray(m0_np[index].reshape(n_blocks, block)),
                *consts,
                jnp.asarray(c * chunk * dt),
                chunk,
            )
        ).reshape(-1)[: alive.size]
        hit = first < chunk
        step_index = c * chunk + first[hit]
        tau[alive[hit]] = np.minimum(step_index * dt, horizon)
        alive = alive[~hit]
    return tau


@partial(jax.jit, static_argnames=("n",))
def _select(
    cand_raan: Array, cand_m0: Array, score: Array, inc: Array, n: int, clearance: Array, tiebreak: Array
) -> tuple[Array, Array, Array, Array]:
    """Priority greedy: repeatedly take the best-scoring candidate that is not within
    `clearance` (rad) of one already taken. Ties in `score` go to the candidate with the
    larger separation from those taken. Returns raan, m0, index, valid."""

    def place(k: int, state: tuple[Array, Array, Array, Array, Array, Array]) -> tuple[Array, ...]:
        blocked, own, out_r, out_m, out_i, valid = state
        masked = jnp.where(blocked, -jnp.inf, score + tiebreak * jnp.minimum(own, math.pi))
        best = jnp.argmax(masked)
        valid = valid & jnp.isfinite(masked[best])
        r, m = cand_raan[best], cand_m0[best]
        a = alpha_min_asin(cand_raan - r, cand_m0 - m, inc, inc)
        return (
            blocked | (a < clearance),
            jnp.minimum(own, a),
            out_r.at[k].set(r),
            out_m.at[k].set(m),
            out_i.at[k].set(best.astype(jnp.int32)),
            valid,
        )

    init = (
        jnp.zeros(cand_raan.shape, dtype=bool),
        jnp.full(cand_raan.shape, jnp.inf),
        jnp.zeros(n),
        jnp.zeros(n),
        jnp.zeros(n, dtype=jnp.int32),
        jnp.asarray(True),
    )
    _, _, out_r, out_m, out_i, valid = jax.lax.fori_loop(0, n, place, init)
    return out_r, out_m, out_i, valid


def score_pool(
    key: Array,
    inc: float,
    bg_raan: Array,
    bg_m0: Array,
    bg_inc: Array,
    radius: float,
    threshold_angle: float,
    horizon: float,
    pool_size: int,
    pool: str = "kronecker",
    dt: float | None = None,
) -> tuple[Array, Array, NDArray[np.floating]]:
    """A candidate pool (as `rules.greedy_maximin` builds it) and each candidate's time to
    first conjunction with the background in seconds, capped at `horizon`."""
    cand_raan, cand_m0 = _pool(key, pool_size, pool)
    tau = first_conjunction_times(cand_raan, cand_m0, inc, bg_raan, bg_m0, bg_inc, radius, threshold_angle, horizon, dt)
    return cand_raan, cand_m0, tau


def select_time_aware(
    cand_raan: Array,
    cand_m0: Array,
    tau: NDArray[np.floating],
    inc: float,
    n: int,
    own_clearance: float,
    horizon: float,
    step: float,
) -> tuple[Array, Array, NDArray[np.floating]]:
    """Take n candidates in order of decreasing `tau`, skipping any within `own_clearance` (rad of
    closest approach) of one already taken. Ties (every candidate that survives the whole horizon)
    go to the candidate farthest from those already taken. `step` is the time grid of `tau`.

    Returns (raan, m0, tau of the selected) in insertion order; tau is non-increasing.
    Raises ValueError if the pool cannot supply n satellites at that clearance.
    """
    # Tie-break weight: far below the smallest score gap between distinct grid times.
    tiebreak = 1e-3 * min(step, horizon) / horizon / math.pi
    out_r, out_m, out_i, valid = _select(
        cand_raan,
        cand_m0,
        jnp.asarray(tau / horizon),
        jnp.asarray(inc),
        n,
        jnp.asarray(own_clearance),
        jnp.asarray(tiebreak),
    )
    if not bool(valid):
        raise ValueError(
            f"pool of {cand_raan.shape[0]} cannot supply {n} satellites at own_clearance={own_clearance:.3g} rad; "
            "enlarge the pool or lower the clearance"
        )
    return out_r, out_m, tau[np.asarray(out_i)]


def greedy_time_aware(
    key: Array,
    n: int,
    inc: float,
    bg_raan: Array,
    bg_m0: Array,
    bg_inc: Array,
    radius: float,
    threshold_angle: float,
    horizon: float,
    own_clearance: float,
    pool_size: int,
    pool: str = "kronecker",
    dt: float | None = None,
) -> tuple[Array, Array, NDArray[np.floating]]:
    """Place n satellites at inclination `inc`, each at the unblocked candidate whose first
    conjunction with the background is latest.

    A fixed pool of `pool_size` candidates is scored once (`score_pool`), then satellites are
    taken in order of decreasing time to first conjunction (`select_time_aware`), so the
    operator's own closest approach is at least `own_clearance` (rad).

    Returns (raan, m0, tau) in insertion order, tau the selected satellites' times to first
    conjunction in seconds, non-increasing. min(tau) is the time before which, in the
    mean-element model, no cross-operator conjunction can occur.
    """
    cand_raan, cand_m0, tau = score_pool(
        key, inc, bg_raan, bg_m0, bg_inc, radius, threshold_angle, horizon, pool_size, pool, dt
    )
    step = dt if dt is not None else time_step(radius, inc, np.asarray(bg_inc), threshold_angle)
    return select_time_aware(cand_raan, cand_m0, tau, inc, n, own_clearance, horizon, step)
