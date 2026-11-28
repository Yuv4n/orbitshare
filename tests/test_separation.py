"""Properties of the closed forms. These define the contract of separation.py."""

import math

import jax.numpy as jnp
import numpy as np
from hypothesis import given
from hypothesis import strategies as st

from orbitshare.separation import alpha_min_acos, alpha_min_asin

angle = st.floats(0.0, 2 * math.pi, allow_nan=False)
incl = st.floats(0.0, math.pi, allow_nan=False)


@given(angle, angle, incl, incl)
def test_forms_agree(d_raan: float, d_m0: float, i1: float, i2: float) -> None:
    a = alpha_min_asin(jnp.asarray(d_raan), jnp.asarray(d_m0), jnp.asarray(i1), jnp.asarray(i2))
    b = alpha_min_acos(jnp.asarray(d_raan), jnp.asarray(d_m0), jnp.asarray(i1), jnp.asarray(i2))
    # acos loses accuracy near alpha = 0, so compare with an absolute tolerance
    np.testing.assert_allclose(a, b, atol=1e-6)


@given(angle, angle, incl, incl)
def test_range(d_raan: float, d_m0: float, i1: float, i2: float) -> None:
    a = float(alpha_min_asin(jnp.asarray(d_raan), jnp.asarray(d_m0), i1, i2))
    assert 0.0 <= a <= math.pi + 1e-12


@given(angle, angle, incl, incl)
def test_symmetric(d_raan: float, d_m0: float, i1: float, i2: float) -> None:
    fwd = alpha_min_asin(jnp.asarray(d_raan), jnp.asarray(d_m0), i1, i2)
    rev = alpha_min_asin(jnp.asarray(-d_raan), jnp.asarray(-d_m0), i2, i1)
    np.testing.assert_allclose(fwd, rev, atol=1e-12)


@given(st.floats(0.0, 2 * math.pi), incl)
def test_same_plane_is_phase_gap(d_m0: float, inc: float) -> None:
    expected = min(d_m0, 2 * math.pi - d_m0)
    got = alpha_min_asin(jnp.asarray(0.0), jnp.asarray(d_m0), inc, inc)
    np.testing.assert_allclose(got, expected, atol=1e-12)


@given(incl)
def test_identical_satellites(inc: float) -> None:
    assert float(alpha_min_asin(jnp.asarray(0.0), jnp.asarray(0.0), inc, inc)) < 1e-12


@given(angle, incl)
def test_raan_pi_branch(d_m0: float, inc: float) -> None:
    """d_raan = pi is the tan singularity; result must be finite."""
    a = alpha_min_asin(jnp.asarray(math.pi), jnp.asarray(d_m0), inc, inc)
    assert bool(jnp.isfinite(a))


def test_broadcasts() -> None:
    d = jnp.linspace(0.0, 1.0, 7)
    assert alpha_min_asin(d, d[:, None], 0.9, 1.2).shape == (7, 7)


def _dot_product_form(d_raan: float, d_m0: float, i1: float, i2: float) -> float:
    """Third, independent implementation: build the rotated plane vectors and take dot products."""

    def basis(raan: float, inc: float, m: float) -> tuple[np.ndarray, np.ndarray]:
        p = np.array([math.cos(raan), math.sin(raan), 0.0])
        q = np.array([-math.sin(raan) * math.cos(inc), math.cos(raan) * math.cos(inc), math.sin(inc)])
        return math.cos(m) * p + math.sin(m) * q, -math.sin(m) * p + math.cos(m) * q

    p1, q1 = basis(d_raan, i1, d_m0)
    p2, q2 = basis(0.0, i2, 0.0)
    a, b, c, d = p1 @ p2, q1 @ p2, p1 @ q2, q1 @ q2
    return math.acos(min(1.0, (a + d) / 2 + math.sqrt((a - d) ** 2 + (b + c) ** 2) / 2))


@given(angle, angle, incl, incl)
def test_matches_dot_product_derivation(d_raan: float, d_m0: float, i1: float, i2: float) -> None:
    got = float(alpha_min_asin(jnp.asarray(d_raan), jnp.asarray(d_m0), i1, i2))
    np.testing.assert_allclose(got, _dot_product_form(d_raan, d_m0, i1, i2), atol=1e-6)


def test_head_on_planes_float32() -> None:
    """Same plane traversed in opposite directions: every pair collides head-on.

    k^2 = (1 + cos gamma) / 2 cancels to rounding noise here, and its square root
    turned that noise into separations of kilometres in float32. The hypot form
    keeps it below a few metres at 550 km.
    """
    rng = np.random.default_rng(0)
    i1 = rng.uniform(0.2, 1.4, 2000)
    d_m0 = rng.uniform(-3.0, 3.0, 2000)
    radius = 6_378_137.0 + 550e3
    for dtype, limit_m in ((np.float32, 5.0), (np.float64, 1e-3)):
        a = alpha_min_asin(
            jnp.full(2000, math.pi, dtype=dtype),
            jnp.asarray(d_m0, dtype=dtype),
            jnp.asarray(i1, dtype=dtype),
            jnp.asarray(math.pi - i1, dtype=dtype),
        )
        assert float(jnp.max(2.0 * radius * jnp.sin(a / 2.0))) < limit_m


def test_equatorial_prograde_against_retrograde_collides() -> None:
    """Both atan2 arguments vanish; k = 0 must still give a collision."""
    assert float(alpha_min_asin(0.7, 1.9, 0.0, math.pi)) < 1e-12


def _bruteforce(d_raan: float, d_m0: float, i1: float, i2: float, steps: int = 4000) -> float:
    """Smallest angle between the satellites over one period, from rotation matrices alone."""

    def rot_z(a: float) -> np.ndarray:
        c, s = math.cos(a), math.sin(a)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

    def rot_x(a: float) -> np.ndarray:
        c, s = math.cos(a), math.sin(a)
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])

    t = np.linspace(0.0, 2.0 * math.pi, steps, endpoint=False)
    circle = np.stack([np.cos(t), np.sin(t), np.zeros_like(t)], axis=1)
    r1 = (circle @ rot_x(i1).T) @ rot_z(d_raan).T
    shifted = np.stack([np.cos(t - d_m0), np.sin(t - d_m0), np.zeros_like(t)], axis=1)
    r2 = shifted @ rot_x(i2).T
    ang = np.arctan2(np.linalg.norm(np.cross(r1, r2), axis=1), np.sum(r1 * r2, axis=1))
    return float(ang.min())


def test_matches_rotation_matrix_bruteforce_for_unwrapped_angles() -> None:
    """Angles outside [-pi, pi] exercise the atan2 branch (cos(d_raan / 2) < 0)."""
    rng = np.random.default_rng(1)
    for _ in range(40):
        d_raan, d_m0 = rng.uniform(-9.0, 9.0, 2)
        i1, i2 = rng.uniform(0.0, math.pi, 2)
        got = float(alpha_min_asin(d_raan, d_m0, i1, i2))
        # grid minimum overshoots the true minimum by at most (h v)^2 / 2: use a loose bound
        assert _bruteforce(d_raan, d_m0, i1, i2) - got < 2e-3
        assert got <= _bruteforce(d_raan, d_m0, i1, i2) + 1e-12
