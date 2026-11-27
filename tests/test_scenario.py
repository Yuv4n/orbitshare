import math

from orbitshare import scenario


def test_loads_default() -> None:
    s = scenario.load()
    assert s.background.total % s.background.planes == 0
    assert s.operator.n_max % s.walker_planes == 0
    assert 0 < s.threshold_angle < math.pi
    assert set(s.rule_names) <= {"random", "walker", "kronecker", "halton", "greedy_maximin"}
