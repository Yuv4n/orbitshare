"""Cross-checks between orbitshare's analytic model and cascade's numerical propagation.

Skipped automatically where cascade is not installed (CI installs only the pip
dependencies; cascade comes from conda-forge).
"""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

csc = pytest.importorskip("cascade")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

from exp_b_drift import MU, circular_states, elements_from_states, mean_element_states  # noqa: E402

from orbitshare.drift import nodal_rate  # noqa: E402
from orbitshare.separation import alpha_min_asin_np  # noqa: E402

RADIUS = 6378137.0 + 550e3
J2_ONLY = dict(J2=True, J3=False, J4=False, C22S22=False, drag=False)


def _mean_a(state: np.ndarray, dyn: object, samples: int = 128) -> np.ndarray:
    sim = csc.sim(state, 135.0, dyn=dyn)
    period = 2 * math.pi * math.sqrt(RADIUS**3 / MU)
    acc = np.zeros(len(state))
    for t in np.linspace(period / samples, period, samples):
        sim.propagate_until(t)
        st = np.asarray(sim.state)
        acc += 1.0 / (2.0 / np.linalg.norm(st[:, :3], axis=1) - (st[:, 3:6] ** 2).sum(1) / MU)
    return acc / samples


@pytest.mark.slow
def test_mean_element_initialisation() -> None:
    """Equal starting radius gives km-level mean-a errors; the calibrated start gives < 1 m."""
    rng = np.random.default_rng(0)
    raan, u = rng.uniform(0, 2 * np.pi, (2, 12))
    inc = np.radians(np.where(np.arange(12) < 6, 70.0, 53.0))
    dyn = csc.dynamics.simple_earth(**J2_ONLY)
    naive = np.abs(_mean_a(circular_states(RADIUS, raan, u, inc), dyn) - RADIUS).max()
    calibrated = np.abs(_mean_a(mean_element_states(RADIUS, raan, u, inc, dyn, 135.0), dyn) - RADIUS).max()
    assert naive > 1000.0
    assert calibrated < 1.0


@pytest.mark.slow
def test_nodal_regression_matches_cascade() -> None:
    """Ten days of J2 propagation: mean RAAN change within 1% of the analytic rate."""
    n = 24
    raan = np.zeros(n)
    u = np.linspace(0, 2 * np.pi, n, endpoint=False) + 1e-9
    for inc_deg in (53.0, 70.0):
        inc = np.full(n, math.radians(inc_deg))
        dyn = csc.dynamics.simple_earth(**J2_ONLY)
        sim = csc.sim(mean_element_states(RADIUS, raan, u, inc, dyn, 135.0), 135.0, dyn=dyn)
        sim.propagate_until(10 * 86400.0)
        measured = np.angle(np.mean(np.exp(1j * elements_from_states(np.asarray(sim.state))[0])))
        predicted = nodal_rate(RADIUS, math.radians(inc_deg)) * 10 * 86400.0
        assert measured == pytest.approx(predicted, rel=0.01)


@pytest.mark.slow
def test_closed_form_predicts_cascade_closest_approach() -> None:
    """Two same-inclination satellites: cascade's closest approach over a day matches the closed form."""
    inc = np.full(2, math.radians(70.0))
    d_raan = -0.05
    # Choose the phase so that dF = 0.0015 rad: a designed pass at about 10 km.
    phi = math.atan2(-math.sin(d_raan / 2) * math.cos(inc[0]), math.cos(d_raan / 2))
    d_m0 = 0.0015 + 2 * phi
    raan = np.array([0.0, -d_raan])
    u = np.array([1e-9, 1e-9 - d_m0])
    dyn = csc.dynamics.simple_earth(**J2_ONLY)
    sim = csc.sim(mean_element_states(RADIUS, raan, u, inc, dyn, 135.0), 135.0, dyn=dyn,
                  conj_thresh=50_000.0, min_coll_radius=float("inf"))
    sim.propagate_until(86400.0)
    predicted = 2 * RADIUS * math.sin(alpha_min_asin_np(raan[0] - raan[1], u[0] - u[1], inc[0], inc[1]) / 2)
    measured = float(sim.conjunctions["dist"].min())
    # J2 short-period terms move each satellite by up to a few km; same-inclination
    # pairs share most of that motion, so agreement is far tighter than the wobble.
    assert measured == pytest.approx(predicted, abs=500.0)
