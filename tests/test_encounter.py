"""Encounter geometry against the closed form and against brute force."""

import math

import jax.numpy as jnp
import numpy as np
import pytest

from orbitshare import encounter
from orbitshare import shortperiod as sp
from orbitshare.separation import alpha_min_asin, miss_distance

RADIUS = 6_928_137.0


def _mean(raan: np.ndarray, u: np.ndarray, inc: np.ndarray) -> sp.Mean:
    z = jnp.zeros(raan.shape)
    return sp.Mean(jnp.asarray(raan), jnp.asarray(u), jnp.asarray(inc), jnp.full(raan.shape, RADIUS), z, z)


@pytest.mark.parametrize("seed", range(4))
def test_uncorrected_miss_equals_the_closed_form(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n = 300
    raan1, raan2, u1, u2 = rng.uniform(0, 2 * math.pi, (4, n))
    i1, i2 = rng.uniform(0.3, 2.8, (2, n))
    m1, m2 = _mean(raan1, u1, i1), _mean(raan2, u2, i2)
    expected = np.asarray(miss_distance(alpha_min_asin(raan1 - raan2, u1 - u2, i1, i2), RADIUS))
    for branch in (0, 1):
        miss, _ = encounter.true_miss(m1, m2, branch=branch, corrected=False)
        np.testing.assert_allclose(np.asarray(miss), expected, atol=1e-3)


def test_miss_vector_is_perpendicular_to_the_relative_velocity() -> None:
    rng = np.random.default_rng(9)
    raan1, raan2, u1, u2 = rng.uniform(0, 2 * math.pi, (4, 100))
    i1, i2 = rng.uniform(0.3, 2.8, (2, 100))
    m1, m2 = _mean(raan1, u1, i1), _mean(raan2, u2, i2)
    _, vec = encounter.true_miss(m1, m2, corrected=False)
    _, v_hat = encounter.mean_encounter(m1, m2)
    assert float(jnp.max(jnp.abs(jnp.sum(vec * v_hat, -1)))) < 1e-6


def test_closest_approach_matches_a_scan_over_psi() -> None:
    """The analytic psi minimises the distance of two unit circles advanced together."""
    rng = np.random.default_rng(3)
    raan1, raan2, u1, u2 = rng.uniform(0, 2 * math.pi, (4, 20))
    i1, i2 = rng.uniform(0.3, 2.8, (2, 20))
    m1, m2 = _mean(raan1, u1, i1), _mean(raan2, u2, i2)
    psi, _ = encounter.mean_encounter(m1, m2)
    grid = np.linspace(0, 2 * math.pi, 20001)
    for k in range(20):
        a, b = sp.frame(m1.raan[k], m1.u[k], m1.inc[k]), sp.frame(m2.raan[k], m2.u[k], m2.inc[k])
        pos1 = np.cos(grid)[:, None] * np.asarray(a[0]) + np.sin(grid)[:, None] * np.asarray(a[1])
        pos2 = np.cos(grid)[:, None] * np.asarray(b[0]) + np.sin(grid)[:, None] * np.asarray(b[1])
        dist = np.linalg.norm(pos1 - pos2, axis=1)
        best = grid[int(np.argmin(dist))]
        diff = abs((float(psi[k]) - best + math.pi / 2) % math.pi - math.pi / 2)
        assert diff < 2e-3
