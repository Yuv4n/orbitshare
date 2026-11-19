"""Vectorised screening built on `separation.alpha_min_asin`.

A population is three equal-length arrays: raan, m0, inc (radians). Mixed
inclinations are allowed, so the background and the deploying operator can be
concatenated into one population.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

Array = jax.Array


def pairwise_alpha(raan: Array, m0: Array, inc: Array) -> Array:
    """(N, N) matrix of minimum separations. Diagonal set to +inf.

    Build with broadcasting or a double vmap; jit the public entry point.
    Memory is O(N^2): fine to N ~ 10^4 in float32, document the limit.
    """
    raise NotImplementedError


def min_separation(raan: Array, m0: Array, inc: Array) -> Array:
    """Smallest separation over all distinct pairs (scalar)."""
    return jnp.min(pairwise_alpha(raan, m0, inc))


def count_below(alpha_matrix: Array, threshold_angle: float) -> Array:
    """Number of distinct pairs (i < j) with separation below the threshold."""
    upper = jnp.triu(alpha_matrix < threshold_angle, k=1)
    return jnp.sum(upper)


def candidate_scores(
    cand_raan: Array,
    cand_m0: Array,
    cand_inc: Array,
    pop_raan: Array,
    pop_m0: Array,
    pop_inc: Array,
) -> Array:
    """(K,) array: for each candidate, its minimum separation from the population.

    This is the hot loop of greedy maximin: O(K * N) per insertion. vmap over
    candidates; jit. Return +inf when the population is empty.
    """
    raise NotImplementedError
