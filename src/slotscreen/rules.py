"""Insertion rules. Each returns (raan, m0) arrays of length n in [0, 2*pi),
in insertion order: element k is the k-th satellite placed.

Rules that ignore the background (random, walker, kronecker, halton) take no
population argument. Greedy maximin sees the background and every satellite
already placed.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

Array = jax.Array
TWO_PI = 2.0 * jnp.pi


class Population(NamedTuple):
    raan: Array
    m0: Array
    inc: Array


def walker(total: int, planes: int, phasing: int) -> tuple[Array, Array]:
    """Walker i:T/P/F lattice.

        raan_j = 2 pi j / P
        m0_jk  = 2 pi k / S + 2 pi F j / T,   S = T / P

    Return in bit-reversed plane order, then by slot, so that any prefix is
    spread across the torus (this is what makes it usable incrementally).
    """
    raise NotImplementedError


def random_uniform(key: Array, n: int) -> tuple[Array, Array]:
    """Uniform on the torus."""
    k1, k2 = jax.random.split(key)
    return (
        jax.random.uniform(k1, (n,), maxval=TWO_PI),
        jax.random.uniform(k2, (n,), maxval=TWO_PI),
    )


def kronecker(n: int, shift: tuple[float, float] = (0.0, 0.0)) -> tuple[Array, Array]:
    """x_k = frac(shift + k * v), scaled by 2 pi, with v from the plastic number
    (rho^3 = rho + 1, v = (1/rho, 1/rho^2)). Check the construction before
    citing it in the note.
    """
    raise NotImplementedError


def halton(n: int, bases: tuple[int, int] = (2, 3), skip: int = 1) -> tuple[Array, Array]:
    """Halton points in bases (2, 3), scaled by 2 pi. Skip the first point (0, 0)."""
    raise NotImplementedError


def greedy_maximin(
    key: Array,
    n: int,
    inc: float,
    background: Population,
    pool_size: int,
) -> tuple[Array, Array]:
    """Place n satellites at inclination inc, one at a time.

    At each step: draw a pool of `pool_size` candidates (a randomly shifted
    Kronecker set), score them with `screen.candidate_scores` against the
    background plus everything already placed, and keep the argmax.

    Write the step as a pure function and drive it with jax.lax.fori_loop or
    scan over a preallocated buffer, so the whole fill compiles once.
    """
    raise NotImplementedError


RULES = ("random", "walker", "kronecker", "halton", "greedy_maximin")
