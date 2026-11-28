"""Time to first conjunction along the secular drift, and the rule built on it."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from orbitshare import rules, timeaware
from orbitshare.drift import relative_drift
from orbitshare.separation import alpha_min_asin, alpha_min_asin_np

RADIUS = 6_928_137.0
INC_OP, INC_BG = 1.2217, 0.9250  # 70 and 53 degrees
THRESHOLD = 0.02  # rad: a large angle, so that small tests see hits within hours
HORIZON = 2 * 86_400.0


def _background(total: int = 60, planes: int = 10, phasing: int = 1) -> rules.Population:
    raan, m0 = rules.walker(total, planes, phasing)
    return rules.Population(raan, m0, jnp.full((total,), INC_BG))


def _candidates(n: int, seed: int = 3) -> tuple[jax.Array, jax.Array]:
    return rules.random_uniform(jax.random.PRNGKey(seed), n)


def test_relative_rates_come_from_drift() -> None:
    inc_bg = np.array([INC_BG, INC_BG, 0.5, INC_BG])
    w_raan, w_u = timeaware.relative_rates(RADIUS, INC_OP, inc_bg)
    for j, value in enumerate(inc_bg):
        expected = relative_drift(RADIUS, INC_OP, float(value))
        assert (w_raan[j], w_u[j]) == pytest.approx(expected, rel=1e-14)


def test_max_phase_rate_matches_finite_differences() -> None:
    """d(dF)/dt from the analytic derivative against an unwrapped numerical dF(t)."""
    w_raan, w_u = relative_drift(RADIUS, INC_OP, INC_BG)
    t = np.linspace(0.0, 200 * 86_400.0, 800_001)  # d_raan sweeps more than a full turn
    d_raan = 0.0 + w_raan * t
    half = d_raan / 2.0
    phi = np.unwrap(
        np.arctan2(-np.sin(half) * np.cos((INC_OP + INC_BG) / 2), np.cos(half) * np.cos((INC_OP - INC_BG) / 2)),
        period=math.pi,  # phi is defined modulo pi once it enters dF = d_m0 - 2 phi (a 2 pi jump in dF)
    )
    d_f = 0.9 + w_u * t - 2.0 * phi
    numeric = float(np.max(np.abs(np.gradient(d_f, t))))
    assert timeaware.max_phase_rate(w_raan, w_u, INC_OP, INC_BG) == pytest.approx(numeric, rel=2e-3)


def test_time_step_cannot_skip_the_band() -> None:
    dt = timeaware.time_step(RADIUS, INC_OP, np.array([INC_BG]), THRESHOLD)
    w_raan, w_u = relative_drift(RADIUS, INC_OP, INC_BG)
    assert dt * timeaware.max_phase_rate(w_raan, w_u, INC_OP, INC_BG) == pytest.approx(THRESHOLD)


def _brute_first_hit(
    cand: tuple[jax.Array, jax.Array], bg: rules.Population, threshold: float, times: np.ndarray
) -> np.ndarray:
    w_raan, w_u = relative_drift(RADIUS, INC_OP, INC_BG)
    cr, cm = np.asarray(cand[0]), np.asarray(cand[1])
    out = np.full(len(cr), np.inf)
    for t in times[::-1]:  # fill backwards so that the earliest hit wins
        a = alpha_min_asin_np(
            cr[:, None] - np.asarray(bg.raan)[None, :] + w_raan * t,
            cm[:, None] - np.asarray(bg.m0)[None, :] + w_u * t,
            INC_OP,
            INC_BG,
        )
        out = np.where(a.min(axis=1) < threshold, t, out)
    return out


def test_first_hit_times_bracket_a_fine_grid() -> None:
    """The grid hit is within one step of the first crossing found on a grid eight times finer."""
    bg, cand = _background(), _candidates(60)
    dt = timeaware.time_step(RADIUS, INC_OP, np.asarray(bg.inc), THRESHOLD)
    tau = timeaware.first_conjunction_times(
        cand[0], cand[1], INC_OP, bg.raan, bg.m0, bg.inc, RADIUS, THRESHOLD, HORIZON
    )
    fine = _brute_first_hit(cand, bg, THRESHOLD, np.arange(0.0, HORIZON + dt, dt / 8.0))
    hit = tau < HORIZON
    assert hit.sum() > 10 and (~hit).sum() >= 0  # the test must exercise real hits
    assert np.all(fine[hit] <= tau[hit] + 1e-9)
    assert np.all(tau[hit] - fine[hit] <= dt + 1e-9)
    # A candidate that never hits on the coarse grid does not hit on the fine one before the horizon
    # by more than the unresolved edge (at most one step).
    assert np.all(fine[~hit] >= HORIZON - dt)


def test_independent_of_block_and_chunk() -> None:
    bg, cand = _background(), _candidates(50)
    args = (cand[0], cand[1], INC_OP, bg.raan, bg.m0, bg.inc, RADIUS, THRESHOLD, HORIZON)
    a = timeaware.first_conjunction_times(*args, block=8, chunk=3)
    b = timeaware.first_conjunction_times(*args, block=64, chunk=16)
    np.testing.assert_array_equal(a, b)


def test_no_background_means_no_conjunction() -> None:
    cand = _candidates(5)
    empty = jnp.zeros(0)
    tau = timeaware.first_conjunction_times(cand[0], cand[1], INC_OP, empty, empty, empty, RADIUS, THRESHOLD, HORIZON)
    np.testing.assert_array_equal(tau, np.full(5, HORIZON))


def test_a_pair_crossing_zero_is_found_at_the_right_time() -> None:
    """One background satellite, one candidate, dF decreasing through zero at a known time."""
    w_raan, w_u = relative_drift(RADIUS, INC_OP, INC_BG)
    # Choose the candidate so that, at time t_star, d_raan = 0 and d_m0 = 0 (so dF = 0 exactly).
    t_star = 20_000.0
    bg_raan, bg_m0 = jnp.zeros(1), jnp.zeros(1)
    cand_raan = jnp.asarray([-w_raan * t_star])
    cand_m0 = jnp.asarray([-w_u * t_star])
    thr = 1e-3
    tau = timeaware.first_conjunction_times(
        cand_raan, cand_m0, INC_OP, bg_raan, bg_m0, jnp.full(1, INC_BG), RADIUS, thr, 86_400.0
    )
    dt = timeaware.time_step(RADIUS, INC_OP, np.array([INC_BG]), thr)
    # The pair is below threshold from shortly before t_star (when |dF| k < thr).
    assert 0.0 < tau[0] <= t_star
    assert t_star - tau[0] <= 2.0 * thr / (0.5 * timeaware.max_phase_rate(w_raan, w_u, INC_OP, INC_BG)) + dt


def _reference_select(
    cand: tuple[jax.Array, jax.Array], tau: np.ndarray, n: int, clearance: float, tiebreak: float
) -> list[int]:
    cr, cm = np.asarray(cand[0]), np.asarray(cand[1])
    score = tau / HORIZON
    blocked = np.zeros(len(cr), dtype=bool)
    own = np.full(len(cr), np.inf)
    chosen = []
    for _ in range(n):
        masked = np.where(blocked, -np.inf, score + tiebreak * np.minimum(own, math.pi))
        best = int(np.argmax(masked))
        chosen.append(best)
        a = alpha_min_asin_np(cr - cr[best], cm - cm[best], INC_OP, INC_OP)
        blocked |= a < clearance
        own = np.minimum(own, a)
    return chosen


def test_selection_matches_a_plain_python_reference() -> None:
    bg = _background()
    key = jax.random.PRNGKey(5)
    n, pool_size, clearance = 12, 600, 0.05
    raan, m0, tau = timeaware.greedy_time_aware(
        key, n, INC_OP, bg.raan, bg.m0, bg.inc, RADIUS, THRESHOLD, HORIZON, clearance, pool_size
    )
    cand = rules._pool(key, pool_size, "kronecker")
    all_tau = timeaware.first_conjunction_times(
        cand[0], cand[1], INC_OP, bg.raan, bg.m0, bg.inc, RADIUS, THRESHOLD, HORIZON
    )
    dt = timeaware.time_step(RADIUS, INC_OP, np.asarray(bg.inc), THRESHOLD)
    tiebreak = 1e-3 * dt / HORIZON / math.pi
    expected = _reference_select(cand, all_tau, n, clearance, tiebreak)
    np.testing.assert_allclose(np.asarray(raan), np.asarray(cand[0])[expected], atol=0, rtol=0)
    np.testing.assert_allclose(np.asarray(m0), np.asarray(cand[1])[expected], atol=0, rtol=0)
    np.testing.assert_allclose(tau, all_tau[expected], atol=0, rtol=0)


def test_selection_invariants() -> None:
    bg = _background()
    n, clearance = 20, 0.04
    raan, m0, tau = timeaware.greedy_time_aware(
        jax.random.PRNGKey(1), n, INC_OP, bg.raan, bg.m0, bg.inc, RADIUS, THRESHOLD, HORIZON, clearance, 2048
    )
    inc = jnp.full((n,), INC_OP)
    a = np.array(alpha_min_asin(raan[:, None] - raan[None, :], m0[:, None] - m0[None, :], inc[:, None], inc[None, :]))
    np.fill_diagonal(a, np.inf)
    assert a.min() >= clearance
    assert np.all(np.diff(tau) <= 1e-9)  # taken in order of decreasing time to first conjunction
    assert raan.shape == m0.shape == (n,)


def test_time_aware_beats_greedy_maximin_on_time_to_first_conjunction() -> None:
    bg = _background()
    n = 15
    key = jax.random.PRNGKey(2)
    g_raan, g_m0 = rules.greedy_maximin(key, n, INC_OP, bg, pool_size=1024)
    tau_greedy = timeaware.first_conjunction_times(
        g_raan, g_m0, INC_OP, bg.raan, bg.m0, bg.inc, RADIUS, THRESHOLD, HORIZON
    )
    _, _, tau_ta = timeaware.greedy_time_aware(
        key, n, INC_OP, bg.raan, bg.m0, bg.inc, RADIUS, THRESHOLD, HORIZON, 0.03, 1024
    )
    assert tau_ta.min() > tau_greedy.min()


def test_pool_too_small_raises() -> None:
    bg = _background()
    with pytest.raises(ValueError, match="cannot supply"):
        timeaware.greedy_time_aware(
            jax.random.PRNGKey(0), 50, INC_OP, bg.raan, bg.m0, bg.inc, RADIUS, THRESHOLD, HORIZON, 1.0, 64
        )
