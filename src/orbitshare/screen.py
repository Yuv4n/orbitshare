"""Vectorised screening built on `separation.alpha_min_asin`.

A population is three equal-length arrays: raan, m0, inc (radians). Mixed
inclinations are allowed, so the background and the deploying operator can be
concatenated into one population.

Memory: `pairwise_alpha` materialises an (N, N) matrix, 4 N^2 bytes in float32
and 8 N^2 in float64 (0.4 GB / 0.8 GB at N = 10^4). `candidate_scores` needs
only (K, N).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from orbitshare.separation import alpha_min_asin

Array = jax.Array


@jax.jit
def pairwise_alpha(raan: Array, m0: Array, inc: Array) -> Array:
    """(N, N) matrix of minimum separations (rad). Diagonal set to +inf.

    `raan`, `m0`, `inc` are length-N arrays in rad (node, argument of latitude at epoch, inclination).
    All satellites are circular and at one radius. Memory is 8 N^2 bytes in float64.
    """
    a = alpha_min_asin(raan[:, None] - raan[None, :], m0[:, None] - m0[None, :], inc[:, None], inc[None, :])
    return jnp.where(jnp.eye(raan.shape[0], dtype=bool), jnp.inf, a)


def min_separation(raan: Array, m0: Array, inc: Array) -> Array:
    """Smallest separation over all distinct pairs (scalar, rad). Arguments as for `pairwise_alpha`."""
    return jnp.min(pairwise_alpha(raan, m0, inc))


def count_below(alpha_matrix: Array, threshold_angle: float) -> Array:
    """Number of distinct pairs (i < j) of an (N, N) matrix of separations (rad) below `threshold_angle` (rad)."""
    upper = jnp.triu(alpha_matrix < threshold_angle, k=1)
    return jnp.sum(upper)


@jax.jit
def candidate_scores(
    cand_raan: Array,
    cand_m0: Array,
    cand_inc: Array,
    pop_raan: Array,
    pop_m0: Array,
    pop_inc: Array,
) -> Array:
    """(K,) array: each candidate's minimum separation from the population.

    The hot loop of greedy maximin, O(K N). Returns +inf for an empty population.
    """
    a = alpha_min_asin(
        cand_raan[:, None] - pop_raan[None, :],
        cand_m0[:, None] - pop_m0[None, :],
        cand_inc[:, None],
        pop_inc[None, :],
    )
    return jnp.min(a, axis=1, initial=jnp.inf)
