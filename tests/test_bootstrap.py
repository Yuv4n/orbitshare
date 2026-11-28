import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

from bootstrap import bootstrap_interval  # noqa: E402


def test_matches_a_naive_bootstrap_over_all_events() -> None:
    """The binomial shortcut has the distribution of resampling every event, zeros included."""
    rng = np.random.default_rng(1)
    n = 2000
    values = np.zeros(n)
    values[:40] = rng.exponential(0.01, 40)
    lo, hi = bootstrap_interval(values[values > 0], n, resamples=20_000, seed=3)
    naive_rng = np.random.default_rng(4)
    sums = np.array([naive_rng.choice(values, n).sum() for _ in range(4000)])
    assert lo == pytest.approx(np.percentile(sums, 2.5), rel=0.06)
    assert hi == pytest.approx(np.percentile(sums, 97.5), rel=0.06)


def test_interval_contains_the_observed_sum_and_is_reproducible() -> None:
    values = np.array([0.001, 0.002, 0.0005, 0.003])
    a = bootstrap_interval(values, 500, seed=7)
    assert a == bootstrap_interval(values, 500, seed=7)
    assert a[0] <= values.sum() <= a[1]


def test_no_events_gives_a_zero_interval() -> None:
    assert bootstrap_interval(np.array([]), 100) == (0.0, 0.0)
    assert bootstrap_interval(np.array([1e-15]), 100) == (0.0, 0.0)
