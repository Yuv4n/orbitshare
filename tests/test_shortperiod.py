"""First-order J2 short-period displacement: internal consistency, and agreement with cascade."""

import math
import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from orbitshare import shortperiod as sp

RADIUS = 6_928_137.0
INC = jnp.asarray([math.radians(70.0), math.radians(53.0), math.radians(97.6), math.radians(30.0)])


def test_periodic_terms_have_zero_mean() -> None:
    u = jnp.linspace(0.0, 2 * math.pi, 4001)[:-1]
    for inc in INC:
        for term in (*sp.periodic_displacement(u, inc, RADIUS), *sp.periodic_elements(u, inc, RADIUS)):
            assert abs(float(jnp.mean(term))) < 1e-6 * float(jnp.max(jnp.abs(term)) + 1e-30)


def test_displacement_components_are_consistent_with_the_element_variations() -> None:
    """y = a (delta_u + c delta_Omega) and z = a (sin u delta_i - s cos u delta_Omega)."""
    u = jnp.linspace(0.0, 2 * math.pi, 997)
    for inc in INC:
        _, y, z = sp.periodic_displacement(u, inc, RADIUS)
        _, d_u, d_i, d_node = sp.periodic_elements(u, inc, RADIUS)
        s, c = jnp.sin(inc), jnp.cos(inc)
        np.testing.assert_allclose(y, RADIUS * (d_u + c * d_node), atol=1e-6)
        np.testing.assert_allclose(z, RADIUS * (jnp.sin(u) * d_i - s * jnp.cos(u) * d_node), atol=1e-6)


def test_size_of_the_terms() -> None:
    """epsilon a = 6.4 km at 550 km, so the 2n radial term is about 1.4 km at 70 degrees."""
    u = jnp.linspace(0.0, 2 * math.pi, 1000)
    x, _, _ = sp.periodic_displacement(u, math.radians(70.0), RADIUS)
    assert float(jnp.max(jnp.abs(x))) == pytest.approx(
        0.25 * float(sp.epsilon(RADIUS)) * RADIUS * math.sin(math.radians(70)) ** 2, rel=1e-3
    )
    assert 1.0e3 < float(jnp.max(jnp.abs(x))) < 2.0e3


@pytest.mark.parametrize("seed", range(3))
def test_injection_on_an_osculating_circle_round_trips(seed: int) -> None:
    """The mean state built from an osculating circle reproduces that circle's position at epoch,
    to the second-order error (epsilon^2 a is a few metres; allow 30 m)."""
    rng = np.random.default_rng(seed)
    raan = jnp.asarray(rng.uniform(0, 2 * math.pi, 200))
    u = jnp.asarray(rng.uniform(0, 2 * math.pi, 200))
    inc = jnp.asarray(rng.uniform(0.2, 2.9, 200))
    r0 = RADIUS + jnp.asarray(rng.uniform(-3e3, 3e3, 200))
    mean = sp.from_osculating_circular(raan, u, inc, r0)
    r, _, _ = sp.frame(raan, u, inc)
    err = jnp.linalg.norm(sp.position(mean) - r0[:, None] * r, axis=-1)
    assert float(jnp.max(err)) < 30.0


def test_eccentricity_vector_rotates_at_the_apsidal_rate() -> None:
    mean = sp.from_osculating_circular(
        jnp.asarray(0.3), jnp.asarray(1.0), jnp.asarray(math.radians(70.0)), jnp.asarray(RADIUS)
    )
    t = 3000.0
    later = sp.advance(mean, t)
    # In the node frame the vector turns by the apsidal rate times t (the periodic part aside, mean.e is homogeneous).
    ex0 = mean.e_r * jnp.cos(mean.u) - mean.e_t * jnp.sin(mean.u)
    ey0 = mean.e_r * jnp.sin(mean.u) + mean.e_t * jnp.cos(mean.u)
    ex1 = later.e_r * jnp.cos(later.u) - later.e_t * jnp.sin(later.u)
    ey1 = later.e_r * jnp.sin(later.u) + later.e_t * jnp.cos(later.u)
    turn = math.atan2(float(ey1), float(ex1)) - math.atan2(float(ey0), float(ex0))
    assert turn == pytest.approx(float(sp.apsidal_rate(mean.a, mean.inc)) * t, rel=1e-9)


csc = pytest.importorskip("cascade")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

from validate_shortperiod import run  # noqa: E402


@pytest.mark.slow
def test_correction_reduces_the_position_error_against_cascade() -> None:
    """Six hours, 12 satellites: the corrected model is at least 5 times closer than the uncorrected one.

    The remaining error grows with time (second-order J2 and the error of the secular rates); after six hours
    it is a few hundred metres, against several kilometres without the correction.
    """
    err, _ = run(RADIUS, 6.0, 30.0, 135.0, n_per=6)
    rms_corrected = float(np.sqrt(np.mean(err["corrected"] ** 2)))
    rms_uncorrected = float(np.sqrt(np.mean(err["uncorrected"] ** 2)))
    assert rms_uncorrected / rms_corrected > 5.0
    assert float(err["corrected"].max()) < 1000.0
