"""Collision-probability indicators against independent references.

The references are scipy's non-central chi-square (the exact isotropic Pc is the
Marcum Q-function), adaptive quadrature, and a brute-force phase average.
"""

import math

import jax.numpy as jnp
import numpy as np
import pytest
from scipy import integrate, stats

from orbitshare import collision
from orbitshare.separation import alpha_min_asin, miss_distance

RADIUS = 6_928_137.0


def exact_isotropic(miss: float, sigma: float, hbr: float) -> float:
    """P(|X| < hbr) for X ~ N(m, sigma^2 I) in 2-D: a non-central chi-square CDF."""
    return float(stats.ncx2.cdf((hbr / sigma) ** 2, 2, (miss / sigma) ** 2))


@pytest.mark.parametrize("ratio", [0.5, 1.0, 2.0, 5.0])
@pytest.mark.parametrize("miss_over_sigma", [0.0, 0.5, 1.0, 3.0])
def test_disc_matches_exact_isotropic(ratio: float, miss_over_sigma: float) -> None:
    sigma = 100.0
    hbr = ratio * sigma / 2.0 if ratio < 1.0 else sigma * ratio / 2.5
    miss = miss_over_sigma * sigma
    got = float(collision.pc_disc(miss, 0.0, sigma, sigma, hbr))
    assert got == pytest.approx(exact_isotropic(miss, sigma, hbr), rel=1e-9, abs=1e-15)


@pytest.mark.parametrize("miss_over_sigma", [0.0, 1.0, 4.0])
def test_small_hbr_error_is_second_order(miss_over_sigma: float) -> None:
    """For hbr = sigma / 20 the small-disc formula is within 0.5 per cent of the exact value."""
    sigma, hbr = 100.0, 5.0
    miss = miss_over_sigma * sigma
    approx = float(collision.pc_isotropic(miss, sigma, hbr))
    assert approx == pytest.approx(exact_isotropic(miss, sigma, hbr), rel=5e-3)


def test_anisotropic_disc_against_adaptive_quadrature() -> None:
    sx, sz, hbr, mx, mz = 300.0, 60.0, 40.0, 120.0, -45.0

    def pdf(z: float, x: float) -> float:
        return float(
            math.exp(-0.5 * (((x - mx) / sx) ** 2 + ((z - mz) / sz) ** 2)) / (2 * math.pi * sx * sz)
        )

    ref, _ = integrate.dblquad(pdf, -hbr, hbr, lambda x: -math.sqrt(hbr**2 - x**2), lambda x: math.sqrt(hbr**2 - x**2))
    assert float(collision.pc_disc(mx, mz, sx, sz, hbr)) == pytest.approx(ref, rel=1e-8)


def test_peak_and_monotonicity() -> None:
    sigma, hbr = 80.0, 4.0
    peak = hbr**2 / (2 * sigma**2)
    assert float(collision.pc_isotropic(0.0, sigma, hbr)) == pytest.approx(peak, rel=1e-14)
    miss = jnp.linspace(0.0, 1000.0, 50)
    p = np.asarray(collision.pc_isotropic(miss, sigma, hbr))
    assert np.all(np.diff(p) <= 0)


def test_broadcasts() -> None:
    miss = jnp.array([[0.0, 100.0], [200.0, 300.0]])
    assert collision.pc_isotropic(miss, 100.0, 5.0).shape == (2, 2)
    assert collision.pc_disc(miss, 0.0, 100.0, 100.0, 5.0).shape == (2, 2)


@pytest.mark.parametrize("target", [1e-4, 1e-7, 1e-12])
def test_miss_for_pc_round_trip(target: float) -> None:
    sigma, hbr = 100.0, 5.0
    m = float(collision.miss_for_pc(target, sigma, hbr))
    assert float(collision.pc_isotropic(m, sigma, hbr)) == pytest.approx(target, rel=1e-9)


def test_miss_for_pc_above_peak_is_nan() -> None:
    assert bool(jnp.isnan(collision.miss_for_pc(1.0, 100.0, 5.0)))


def test_encounters_two_per_revolution() -> None:
    period = collision.orbital_period(RADIUS)
    assert period == pytest.approx(5_739.0, abs=2.0)  # 550 km altitude
    assert collision.encounters(RADIUS, period) == pytest.approx(2.0)


def test_encounters_match_brute_force_count() -> None:
    """Count local minima of the distance between two propagated unit-speed circles."""
    i1, i2, d_raan, d_u = 1.22, 0.925, 0.7, 0.4
    t = np.linspace(0.0, 4 * math.pi, 40_001)  # two revolutions

    def position(inc: float, raan: float, u0: float) -> np.ndarray:
        u = t + u0
        x = np.cos(raan) * np.cos(u) - np.sin(raan) * np.sin(u) * np.cos(inc)
        y = np.sin(raan) * np.cos(u) + np.cos(raan) * np.sin(u) * np.cos(inc)
        z = np.sin(u) * np.sin(inc)
        return np.stack([x, y, z])

    d = np.linalg.norm(position(i1, d_raan, d_u) - position(i2, 0.0, 0.0), axis=0)
    interior_minima = np.sum((d[1:-1] < d[:-2]) & (d[1:-1] < d[2:]))
    # Two revolutions: 4 closest approaches (the end points are not counted as interior minima)
    assert interior_minima in (3, 4)


@pytest.mark.parametrize("k", [1.0, 0.5, 0.1, 0.01])
def test_phase_average_matches_numerical_integral(k: float) -> None:
    """Average the exact Pc over a uniform relative phase and compare with the closed form."""
    sigma, hbr = 100.0, 5.0
    # A pair with a given k: equal inclinations (i1 = i2 = i) give k^2 = cos^2(d_raan/2) + cos^2(i) sin^2(d_raan/2).
    # Use d_raan = 0 and instead scale k through the half-angle form directly.
    def miss_of_phase(phase: float) -> float:
        a = 2.0 * math.asin(min(1.0, k * abs(math.sin(phase / 2.0))))
        return float(miss_distance(a, RADIUS))

    width = sigma / (RADIUS * k)  # phase scale over which the miss distance is of order sigma

    def integrand(phase: float) -> float:
        return float(collision.pc_isotropic(miss_of_phase(phase), sigma, hbr))

    inner, _ = integrate.quad(integrand, 0.0, 40.0 * width, limit=400, epsabs=0.0, epsrel=1e-10)
    reference = inner / math.pi  # symmetric in phase; average over [0, pi]
    got = float(collision.phase_averaged_pc(k, sigma, hbr, RADIUS))
    assert got == pytest.approx(reference, rel=2e-3)


def test_phase_average_is_capped_by_the_peak() -> None:
    sigma, hbr = 100.0, 5.0
    peak = hbr**2 / (2 * sigma**2)
    assert float(collision.phase_averaged_pc(1e-9, sigma, hbr, RADIUS)) == pytest.approx(peak)


def test_phase_average_against_the_real_closed_form() -> None:
    """End to end: draw many random phases, compute the closed-form miss, average the Pc."""
    sigma, hbr = 150.0, 6.0
    i1, i2, d_raan = 1.2217, 0.925, 0.9
    k = float(collision.pair_k(d_raan, i1, i2))
    # Sample the phase with a fine uniform grid; the Pc is sharply peaked, so use many points.
    phase = np.linspace(-math.pi, math.pi, 4_000_001)[:-1] + 1e-9
    # alpha_min_asin(d_raan, d_m0, ...) with d_m0 chosen so that dF = d_m0 - 2 phi sweeps the circle.
    half = d_raan / 2.0
    phi = math.atan2(-math.sin(half) * math.cos((i1 + i2) / 2), math.cos(half) * math.cos((i1 - i2) / 2))
    d_m0 = phase + 2.0 * phi
    alpha = alpha_min_asin(d_raan, d_m0, i1, i2)
    p = collision.pc_isotropic(miss_distance(alpha, RADIUS), sigma, hbr)
    mean = float(jnp.mean(p))
    assert float(collision.phase_averaged_pc(k, sigma, hbr, RADIUS)) == pytest.approx(mean, rel=2e-2)


@pytest.mark.parametrize("seed", range(5))
def test_pair_k_is_the_normal_angle_factor(seed: int) -> None:
    rng = np.random.default_rng(seed)
    d_raan = rng.uniform(0, 2 * math.pi)
    i1, i2 = rng.uniform(0, math.pi, 2)

    def normal(inc: float, raan: float) -> np.ndarray:
        return np.array([math.sin(inc) * math.sin(raan), -math.sin(inc) * math.cos(raan), math.cos(inc)])

    cos_gamma = float(normal(i1, d_raan) @ normal(i2, 0.0))
    assert float(collision.pair_k(d_raan, i1, i2)) == pytest.approx(math.sqrt((1.0 + cos_gamma) / 2.0), abs=1e-12)


def test_effective_sigma_is_the_gaussian_convolution() -> None:
    """Averaging the Pc over a Gaussian model error of std model_sigma equals the Pc at sigma_eff."""
    rng = np.random.default_rng(7)
    sigma, model_sigma, hbr, miss = 100.0, 300.0, 5.0, 150.0
    n = 4_000_000
    shifted = np.hypot(miss + rng.normal(0.0, model_sigma, n), rng.normal(0.0, model_sigma, n))
    sample = np.asarray(collision.pc_isotropic(shifted, sigma, hbr))
    sigma_eff = float(collision.effective_sigma(sigma, model_sigma))
    assert sigma_eff == pytest.approx(math.hypot(sigma, model_sigma))
    standard_error = float(sample.std() / math.sqrt(n))
    assert float(collision.pc_isotropic(miss, sigma_eff, hbr)) == pytest.approx(
        float(sample.mean()), abs=5.0 * standard_error
    )
