"""Closed-form minimum angular separation between two satellites in circular
orbits of equal radius.

Conventions (all angles in radians):
    d_raan = raan_1 - raan_2
    d_m0   = m0_1 - m0_2        (mean anomaly, equivalently argument of latitude, at epoch)
    i1, i2 = inclinations in [0, pi]

Both functions are elementwise and must broadcast over array inputs, so that
`screen.py` can vmap or broadcast them. Physical miss distance = radius * alpha.

Reference: Avendano, Arnas, Linares, Lifson, "Efficient search of optimal
Flower Constellations", arXiv:2003.11970, which restates the
Speckman-Lang-Boyce form and derives the arccos form.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

Array = jax.Array


def alpha_min_asin(d_raan: Array, d_m0: Array, i1: Array, i2: Array) -> Array:
    """Speckman-Lang-Boyce form.

        alpha = 2 |asin( sqrt((1 + cos i1 cos i2 + sin i1 sin i2 cos d_raan) / 2) * sin(dF / 2) )|
        dF    = d_m0 - 2 atan( -tan(d_raan / 2) * cos((i1 + i2) / 2) / cos((i1 - i2) / 2) )

    Implementation notes for you to resolve:
      * tan(d_raan / 2) is singular at d_raan = pi. Handle the branch (atan2, or
        the limit) and add a test at exactly d_raan = pi.
      * Clip the asin argument to [-1, 1] before evaluating.
      * Expected to stay accurate in float32 at small separations. Verify.
    """
    raise NotImplementedError


def alpha_min_acos(d_raan: Array, d_m0: Array, i1: Array, i2: Array) -> Array:
    """Avendano et al. form.

        alpha = acos( (a + d) / 2 + sqrt((a - d)^2 + (b + c)^2) / 2 )

    with a, b, c, d as defined in the paper (trigonometric polynomials in
    d_raan, d_m0, i1, i2). Copy them from the paper, not from memory.

    Hypothesis to test (tests/test_numerics.py): this form loses accuracy
    for small alpha in float32, because acos is ill-conditioned near 1.
    """
    raise NotImplementedError


def alpha_min_asin_np(d_raan, d_m0, i1, i2):  # type: ignore[no-untyped-def]
    """Plain NumPy version of alpha_min_asin, the baseline in experiments/bench.py.

    Same formula, numpy only, no jit. Keep it line-for-line comparable with the
    JAX version so the benchmark measures the backend, not the algorithm.
    """
    raise NotImplementedError


def miss_distance(alpha: Array, radius: float) -> Array:
    """Chord length between the two satellites at closest approach, in metres."""
    return 2.0 * radius * jnp.sin(alpha / 2.0)
