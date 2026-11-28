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
