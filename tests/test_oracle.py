"""Closed form against brute-force propagation: the independent check."""

import math

import jax.numpy as jnp
import numpy as np
import pytest

from slotscreen.oracle import min_separation_bruteforce
from slotscreen.separation import alpha_min_asin


@pytest.mark.slow
@pytest.mark.parametrize("seed", range(25))
def test_closed_form_matches_oracle(seed: int) -> None:
    rng = np.random.default_rng(seed)
    raan1, raan2, m1, m2 = rng.uniform(0, 2 * math.pi, 4)
    i1, i2 = rng.uniform(0, math.pi, 2)
    ref = min_separation_bruteforce(raan1, m1, i1, raan2, m2, i2)
    got = float(alpha_min_asin(jnp.asarray(raan1 - raan2), jnp.asarray(m1 - m2), i1, i2))
    np.testing.assert_allclose(got, ref, atol=1e-8)


def test_oracle_same_plane() -> None:
    ref = min_separation_bruteforce(0.3, 0.0, 0.9, 0.3, 0.5, 0.9)
    np.testing.assert_allclose(ref, 0.5, atol=1e-8)
