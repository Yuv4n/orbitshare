"""Ablation of the greedy maximin design: update strategy, pool size, pool type.

For each configuration and seed, fill the operator's n_max satellites beside the
background and record the final minimum separations, close pairs and wall time
(compile excluded: each configuration is run once untimed first).

Output: results/ablate_greedy.csv
"""

from __future__ import annotations

import csv
import time

import jax
import jax.numpy as jnp

from common import RESULTS, background
from orbitshare import rules, scenario, screen
from orbitshare.separation import miss_distance

SEEDS = (0, 1, 2)
CONFIGS = (
    [("resample", "kronecker", k) for k in (256, 1024)]
    + [("incremental", "kronecker", 2**p) for p in (10, 12, 14, 16, 18, 20)]
    + [("incremental", "uniform", 2**p) for p in (14, 18)]
)


def evaluate(raan, m0, s, bg) -> dict[str, float]:  # type: ignore[no-untyped-def]
    n = raan.shape[0]
    inc_op = jnp.full(n, s.operator.inclination)
    own = screen.pairwise_alpha(raan, m0, inc_op)
    cross = screen.candidate_scores(raan, m0, inc_op, bg.raan, bg.m0, bg.inc)
    thr = s.threshold_angle
    return {
        "own_min_km": float(miss_distance(jnp.min(own), s.radius)) / 1e3,
        "cross_min_km": float(miss_distance(jnp.min(cross), s.radius)) / 1e3,
        "own_pairs_below": int(screen.count_below(own, thr)),
        "cross_sats_below": int(jnp.sum(cross < thr)),
    }


def main() -> None:
    s = scenario.load()
    bg = background(s)
    out = RESULTS / "ablate_greedy.csv"
    with out.open("w", newline="") as f:
        w = None
        for strategy, pool, k in CONFIGS:
            n, inc = s.operator.n_max, s.operator.inclination
            rules.greedy_maximin(jax.random.PRNGKey(99), n, inc, bg, k, pool, strategy)[0].block_until_ready()
            for seed in SEEDS:
                t0 = time.perf_counter()
                raan, m0 = rules.greedy_maximin(jax.random.PRNGKey(seed), n, inc, bg, k, pool, strategy)
                raan.block_until_ready()
                dt = time.perf_counter() - t0
                row = {
                    "strategy": strategy,
                    "pool": pool,
                    "pool_size": k,
                    "seed": seed,
                    "seconds": dt,
                    **evaluate(raan, m0, s, bg),
                }
                if w is None:
                    w = csv.DictWriter(f, fieldnames=list(row))
                    w.writeheader()
                w.writerow(row)
                f.flush()
                print(row)


if __name__ == "__main__":
    main()
