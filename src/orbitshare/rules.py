"""Insertion rules. Each returns (raan, m0) arrays of length n in [0, 2*pi), in
insertion order: element k is the k-th satellite placed.

Rules that ignore what is already in orbit: random, walker, kronecker, halton.
The rule that uses it: greedy_maximin.
"""

from __future__ import annotations

import math
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from orbitshare.separation import alpha_min_asin

Array = jax.Array
TWO_PI = 2.0 * math.pi
# Plastic number: the real root of x^3 = x + 1. The 2-D analogue of the golden ratio.
PLASTIC = 1.3247179572447460260


class Population(NamedTuple):
    """Satellites as three equal-length arrays: node `raan`, argument of latitude `m0` and inclination `inc`, in rad."""

    raan: Array
    m0: Array
    inc: Array


def radical_inverse(k: int, base: int) -> float:
    """Van der Corput radical inverse of the integer `k` >= 0 in an integer `base` >= 2: a number in [0, 1)."""
    x, f = 0.0, 1.0 / base
    while k:
        x += f * (k % base)
        k //= base
        f /= base
    return x


def walker(total: int, planes: int, phasing: int) -> tuple[Array, Array]:
    """Walker i:T/P/F lattice.

        raan_j = 2 pi j / P,   m0_jk = 2 pi k / S + 2 pi F j / T,   S = T / P

    Returned in van der Corput order over planes and slots, so that every prefix
    is spread across the torus (the first P satellites occupy P distinct planes).
    """
    if total % planes:
        raise ValueError(f"total={total} is not divisible by planes={planes}")
    s = total // planes
    plane_order = sorted(range(planes), key=lambda j: radical_inverse(j, 2))
    slot_order = sorted(range(s), key=lambda k: radical_inverse(k, 2))
    raan = np.empty(total)
    m0 = np.empty(total)
    idx = 0
    for k in slot_order:
        for j in plane_order:
            raan[idx] = TWO_PI * j / planes
            m0[idx] = (TWO_PI * k / s + TWO_PI * phasing * j / total) % TWO_PI
            idx += 1
    return jnp.asarray(raan), jnp.asarray(m0)


def random_uniform(key: Array, n: int) -> tuple[Array, Array]:
    """n points uniform on the torus [0, 2 pi)^2, as (raan, m0) in rad. `key` is a JAX PRNG key."""
    k1, k2 = jax.random.split(key)
    return (
        jax.random.uniform(k1, (n,), maxval=TWO_PI),
        jax.random.uniform(k2, (n,), maxval=TWO_PI),
    )


def kronecker(n: int, shift: tuple[float, float] = (0.0, 0.0)) -> tuple[Array, Array]:
    """R2 sequence: x_k = frac(shift + k v), v = (1/rho, 1/rho^2), rho the plastic number, k >= 1.

    Returns (raan, m0) in rad, each in [0, 2 pi). `shift` is in fractions of a turn.
    """
    k = np.arange(1, n + 1, dtype=np.float64)
    x = np.mod(shift[0] + k / PLASTIC, 1.0)
    y = np.mod(shift[1] + k / PLASTIC**2, 1.0)
    return jnp.asarray(TWO_PI * x), jnp.asarray(TWO_PI * y)


def halton(n: int, bases: tuple[int, int] = (2, 3), skip: int = 1) -> tuple[Array, Array]:
    """Halton points in the given bases (default 2, 3) as (raan, m0) in rad, each in [0, 2 pi).

    The first `skip` points of the sequence are skipped (the first is (0, 0)).
    """
    ks = range(skip, skip + n)
    x = np.array([radical_inverse(k, bases[0]) for k in ks])
    y = np.array([radical_inverse(k, bases[1]) for k in ks])
    return jnp.asarray(TWO_PI * x), jnp.asarray(TWO_PI * y)


def _pool(key: Array, pool_size: int, pool: str) -> tuple[Array, Array]:
    if pool == "kronecker":
        shift = jax.random.uniform(key, (2,), maxval=TWO_PI)
        base_r, base_m = kronecker(pool_size)
        return jnp.mod(base_r + shift[0], TWO_PI), jnp.mod(base_m + shift[1], TWO_PI)
    if pool == "uniform":
        k1, k2 = jax.random.split(key)
        return (
            jax.random.uniform(k1, (pool_size,), maxval=TWO_PI),
            jax.random.uniform(k2, (pool_size,), maxval=TWO_PI),
        )
    raise ValueError(f"unknown pool {pool!r}")


@partial(jax.jit, static_argnames=("n", "pool_size", "pool", "strategy"))
def greedy_maximin(
    key: Array,
    n: int,
    inc: float,
    background: Population,
    pool_size: int,
    pool: str = "kronecker",
    strategy: str = "incremental",
) -> tuple[Array, Array]:
    """Place n satellites at inclination `inc`, one at a time, each at the
    candidate whose nearest neighbour (background or already placed) is farthest.

    strategy="incremental" (default): one fixed pool of `pool_size` candidates
        (a randomly shifted R2 set, or uniform points). Each candidate keeps a
        running minimum separation; placing a satellite updates it against that
        one satellite only. Cost O(K (n_bg + n)) in total and O(K) memory, so the
        pool can be very large.
    strategy="resample": a fresh pool every step, each candidate scored against
        the whole population. Cost O(K (n_bg + n)) per step. Kept as the baseline
        for the ablation in experiments/ablate_greedy.py.
    """
    if strategy == "incremental":
        return _greedy_incremental(key, n, inc, background, pool_size, pool)
    if strategy == "resample":
        return _greedy_resample(key, n, inc, background, pool_size, pool)
    raise ValueError(f"unknown strategy {strategy!r}")


def _greedy_incremental(
    key: Array, n: int, inc: float, background: Population, pool_size: int, pool: str
) -> tuple[Array, Array]:
    cr, cm = _pool(key, pool_size, pool)

    def against_background(j: int, score: Array) -> Array:
        a = alpha_min_asin(cr - background.raan[j], cm - background.m0[j], inc, background.inc[j])
        return jnp.minimum(score, a)

    score = jax.lax.fori_loop(0, background.raan.shape[0], against_background, jnp.full(pool_size, jnp.inf))

    def place(k: int, state: tuple[Array, Array, Array]) -> tuple[Array, Array, Array]:
        score, out_r, out_m = state
        best = jnp.argmax(score)
        r, m = cr[best], cm[best]
        score = jnp.minimum(score, alpha_min_asin(cr - r, cm - m, inc, inc)).at[best].set(-jnp.inf)
        return score, out_r.at[k].set(r), out_m.at[k].set(m)

    _, out_r, out_m = jax.lax.fori_loop(0, n, place, (score, jnp.zeros(n), jnp.zeros(n)))
    return out_r, out_m


def _greedy_resample(
    key: Array, n: int, inc: float, background: Population, pool_size: int, pool: str
) -> tuple[Array, Array]:
    n_bg = background.raan.shape[0]
    size = n_bg + n
    raan = jnp.zeros(size).at[:n_bg].set(background.raan)
    m0 = jnp.zeros(size).at[:n_bg].set(background.m0)
    incs = jnp.full(size, inc).at[:n_bg].set(background.inc)
    filled = jnp.arange(size) < n_bg

    def body(k: int, state: tuple[Array, Array, Array, Array]) -> tuple[Array, Array, Array, Array]:
        raan, m0, filled, key = state
        key, sub = jax.random.split(key)
        cr, cm = _pool(sub, pool_size, pool)
        a = alpha_min_asin(cr[:, None] - raan[None, :], cm[:, None] - m0[None, :], inc, incs[None, :])
        score = jnp.min(jnp.where(filled[None, :], a, jnp.inf), axis=1)
        best = jnp.argmax(score)
        j = n_bg + k
        return raan.at[j].set(cr[best]), m0.at[j].set(cm[best]), filled.at[j].set(True), key

    raan, m0, _, _ = jax.lax.fori_loop(0, n, body, (raan, m0, filled, key))
    return raan[n_bg:], m0[n_bg:]


RULES = ("random", "walker", "kronecker", "halton", "greedy_maximin")
