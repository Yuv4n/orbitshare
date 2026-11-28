"""Bootstrap interval for a sum of per-event values, most of which are zero.

An expected-collision sum from cascade is the sum of the probabilities of collision of N detected
conjunction events. Almost all are negligible, so the sum is carried by a few events and its sampling
error is large. The bootstrap resamples the N events with replacement and sums each resample.

Resampling N events from a pool in which only M are non-zero is done exactly and cheaply: the number of
non-zero events in a resample is Binomial(N, M / N), and each is drawn uniformly from the non-zero pool.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

CUTOFF = 1e-12  # values below this are treated as zero (the sums are of order 0.01 or more)


def bootstrap_interval(
    values: NDArray[np.floating], n_events: int, resamples: int = 10_000, seed: int = 0, level: float = 0.95
) -> tuple[float, float]:
    """Percentile interval of the sum of `n_events` events whose non-zero values are `values`.

    `values` may contain zeros; they are counted in `n_events` but not stored. Fixed seed, so reproducible.
    """
    pool = np.asarray(values, dtype=float)
    pool = pool[pool > CUTOFF]
    if n_events <= 0 or pool.size == 0:
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    counts = rng.binomial(n_events, pool.size / n_events, size=resamples)
    sums = np.array([rng.choice(pool, size=k).sum() if k else 0.0 for k in counts])
    tail = 100.0 * (1.0 - level) / 2.0
    return float(np.percentile(sums, tail)), float(np.percentile(sums, 100.0 - tail))
