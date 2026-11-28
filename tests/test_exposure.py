"""Expected collisions along the secular drift, against direct integration and the phase average."""

import math

import jax.numpy as jnp
import numpy as np
import pytest

from orbitshare import collision, exposure
from orbitshare.drift import relative_drift
from orbitshare.separation import alpha_min_asin, miss_distance

RADIUS = 6_928_137.0
I1, I2 = 1.2217, 0.9250  # 70 and 53 degrees
W_RAAN, W_U = relative_drift(RADIUS, I1, I2)


def test_continuous_phase_equals_the_atan2_phase_modulo_two_pi() -> None:
    rng = np.random.default_rng(0)
    d_raan = rng.uniform(-8 * math.pi, 8 * math.pi, 5000)
    d_m0 = rng.uniform(-math.pi, math.pi, 5000)
    for i1, i2 in [(I1, I2), (I1, math.pi - I2), (0.2, 2.9), (1.0, 1.0)]:
        half = d_raan / 2.0
        phi = np.arctan2(-np.sin(half) * np.cos((i1 + i2) / 2), np.cos(half) * np.cos((i1 - i2) / 2))
        reference = d_m0 - 2.0 * phi
        got = np.asarray(exposure.continuous_phase(d_raan, d_m0, i1, i2))
        np.testing.assert_allclose(np.abs(np.sin(got / 2)), np.abs(np.sin(reference / 2)), atol=1e-9)


@pytest.mark.parametrize("inclinations", [(I1, I2), (I1, math.pi - I2)])
def test_continuous_phase_has_no_jumps(inclinations: tuple[float, float]) -> None:
    d_raan = np.linspace(0.0, 6 * math.pi, 600_001)
    f = np.asarray(exposure.continuous_phase(d_raan, 0.0, *inclinations))
    assert np.max(np.abs(np.diff(f))) < 1e-3


def test_phase_rate_matches_a_numerical_derivative() -> None:
    t = np.linspace(0.0, 150 * 86_400.0, 600_001)
    f = np.asarray(exposure.continuous_phase(0.3 + W_RAAN * t, 0.2 + W_U * t, I1, I2))
    numeric = np.gradient(f, t)
    analytic = np.asarray(exposure.phase_rate(0.3 + W_RAAN * t, W_RAAN, W_U, I1, I2))
    np.testing.assert_allclose(analytic[10:-10], numeric[10:-10], rtol=1e-6)


def test_matches_direct_time_integration_for_one_pair() -> None:
    """(2 / T) integral of Pc(d(t)) dt, on a 5 s grid with the exact closed-form miss distance."""
    sigma, hbr = 2_000.0, 20.0  # wide kernel so a plain grid resolves it
    t_c = 8_000.0
    d_raan0, d_m00 = 0.4, 0.3
    # Choose d_m0 so that dF = 0 exactly at t_c.
    f_c = float(exposure.continuous_phase(d_raan0 + W_RAAN * t_c, d_m00 + W_U * t_c, I1, I2))
    d_m00 = d_m00 - f_c
    t = np.arange(0.0, 21_600.0, 5.0)
    alpha = alpha_min_asin(d_raan0 + W_RAAN * t, d_m00 + W_U * t, I1, I2)
    pc = collision.pc_isotropic(miss_distance(alpha, RADIUS), sigma, hbr)
    direct = 2.0 / collision.orbital_period(RADIUS) * float(jnp.sum(pc) * 5.0)
    got = float(exposure.expected_collisions(d_raan0, d_m00, W_RAAN, W_U, I1, I2, RADIUS, sigma, hbr, 0.0, 21_600.0))
    assert got == pytest.approx(direct, rel=2e-3)


def test_window_additivity() -> None:
    rng = np.random.default_rng(1)
    d_raan0 = rng.uniform(0, 2 * math.pi, 2000)
    d_m00 = rng.uniform(0, 2 * math.pi, 2000)
    args = (d_raan0, d_m00, W_RAAN, W_U, I1, I2, RADIUS, 100.0, 5.0)
    whole = exposure.expected_collisions(*args, 0.0, 30 * 86_400.0)
    parts = exposure.expected_collisions(*args, 0.0, 11 * 86_400.0) + exposure.expected_collisions(
        *args, 11 * 86_400.0, 30 * 86_400.0
    )
    np.testing.assert_allclose(np.asarray(whole), np.asarray(parts), rtol=1e-6, atol=1e-30)


def test_population_sum_matches_the_phase_average() -> None:
    """Over pairs with random phases, the along-drift sum has the phase-averaged expectation."""
    rng = np.random.default_rng(2)
    n = 400_000
    d_raan0 = rng.uniform(0, 2 * math.pi, n)
    d_m00 = rng.uniform(0, 2 * math.pi, n)
    sigma, hbr, horizon = 100.0, 5.0, 30 * 86_400.0
    along = float(
        jnp.sum(exposure.expected_collisions(d_raan0, d_m00, W_RAAN, W_U, I1, I2, RADIUS, sigma, hbr, 0.0, horizon))
    )
    k = collision.pair_k(d_raan0, I1, I2)
    per_encounter = float(jnp.sum(collision.phase_averaged_pc(k, sigma, hbr, RADIUS)))
    averaged = collision.encounters(RADIUS, horizon) * per_encounter
    # Exact identity in expectation: the crossing rate |dF/dt| / 2 pi cancels the 1 / |dF/dt| of the
    # crossing integral, leaving (2 H / T) hbr^2 / (2 sqrt(2 pi) sigma R k) per pair. Statistical noise
    # comes from the number of crossings (about 0.4 per pair here), a fraction of a per cent.
    assert along == pytest.approx(averaged, rel=0.02)


def test_non_monotone_phase_is_refused() -> None:
    with pytest.raises(ValueError, match="monotonically"):
        exposure.expected_collisions(0.0, 0.0, 1e-6, -1e-6, I1, I2, RADIUS, 100.0, 5.0, 0.0, 1e5)


def test_displaced_expectation_reduces_to_the_plain_one_for_a_wide_sigma() -> None:
    """When sigma is much larger than the displacement, the offset factor is one and both agree."""
    from orbitshare import shortperiod as sp

    rng = np.random.default_rng(5)

    def population(shape: tuple[int, int], inc: float) -> sp.Mean:
        raan = jnp.asarray(rng.uniform(0, 2 * math.pi, shape))
        u = jnp.asarray(rng.uniform(0, 2 * math.pi, shape))
        # Injection radius that makes the mean semi-major axis RADIUS for every satellite.
        r0 = RADIUS + 1.5 * sp.epsilon(RADIUS) * RADIUS * math.sin(inc) ** 2 * jnp.cos(2.0 * u)
        return sp.from_osculating_circular(raan, u, jnp.full(shape, inc), r0)

    mean1, mean2 = population((40, 1), I1), population((1, 60), I2)
    sigma, hbr, horizon = 5.0e5, 5.0, 30 * 86_400.0
    plain_args = (mean1.raan - mean2.raan, mean1.u - mean2.u)
    node_rate = lambda m: (-1.5 * sp.mean_motion_array(m.a) * sp.epsilon(m.a) * jnp.cos(m.inc)).reshape(-1)[0]  # noqa: E731
    w_raan = float(node_rate(mean1) - node_rate(mean2))
    w_u = float(sp.u_rate(mean1).reshape(-1)[0] - sp.u_rate(mean2).reshape(-1)[0])
    plain = exposure.expected_collisions(*plain_args, w_raan, w_u, I1, I2, RADIUS, sigma, hbr, 0.0, horizon)
    displaced = exposure.expected_collisions_displaced(mean1, mean2, sigma, hbr, 0.0, horizon)
    np.testing.assert_allclose(np.asarray(displaced), np.asarray(plain), rtol=2e-3, atol=1e-30)
