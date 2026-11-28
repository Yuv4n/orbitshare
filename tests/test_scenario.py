import math

import pytest

from orbitshare import scenario
from orbitshare.separation import miss_distance


def test_loads_default() -> None:
    s = scenario.load()
    assert s.background.total % s.background.planes == 0
    assert s.operator.n_max % s.walker_planes == 0
    assert 0 < s.threshold_angle < math.pi
    assert set(s.rule_names) <= {"random", "walker", "kronecker", "halton", "greedy_maximin"}


def test_threshold_angle_is_the_chord_angle() -> None:
    """The 5 km threshold is a straight-line distance: it must round-trip through miss_distance."""
    s = scenario.load()
    assert float(miss_distance(s.threshold_angle, s.radius)) == pytest.approx(s.threshold, rel=1e-12)


def test_new_sections_are_loaded_in_si_units() -> None:
    s = scenario.load()
    assert s.collision.hbr == 5.0 and s.collision.sigma == 100.0 and 0 < s.collision.pc_action < 1
    assert s.collision.model_sigma > s.collision.sigma
    assert s.shells.gaps[0] == 0.0 and all(g >= 0 for g in s.shells.gaps)
    assert s.time_aware.horizon == 2 * 86400.0
    assert all(c >= s.threshold for c in s.time_aware.own_clearances)
    assert s.time_aware.screening_margin in s.time_aware.calibration_margins


def test_chord_angle_round_trip() -> None:
    s = scenario.load()
    for d in (1e3, 5e3, 69.4e3):
        assert float(miss_distance(s.chord_angle(d), s.radius)) == pytest.approx(d, rel=1e-12)


def test_holdout_scenarios_differ_from_the_calibration_scenario() -> None:
    s = scenario.load()
    assert len(s.time_aware.holdouts) >= 2
    for h in s.time_aware.holdouts:
        assert (h.background_inclination, h.operator_inclination) != (s.background.inclination, s.operator.inclination)
