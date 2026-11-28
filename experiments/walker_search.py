"""Search Walker parameters (planes P, phasing F) for both constellations.

Background (fixed size 500, P = 20 from the config): report the minimum
self-separation for every F, and confirm the configured F is the best.

Operator (T = n_max at the operator inclination): for every divisor P of T and
every F in [0, P), compute the minimum separation among the operator's own
satellites and against the background. The best (P, F) by own separation is
written to results/walker_best.json and used by the walker rule everywhere.

Column note: `own_pairs_below` counts pairs; `cross_sats_below` counts operator satellites that
have at least one background satellite under the threshold (each has exactly one here).

Outputs: results/walker_background.csv, results/walker_search.csv, results/walker_best.json
"""

from __future__ import annotations

import csv
import json

import jax.numpy as jnp

from common import RESULTS, WALKER_BEST, background
from orbitshare import rules, scenario, screen
from orbitshare.separation import miss_distance


def divisors(t: int) -> list[int]:
    return [p for p in range(1, t + 1) if t % p == 0]


def main() -> None:
    s = scenario.load()
    RESULTS.mkdir(exist_ok=True)

    bg_cfg = s.background
    inc_bg = jnp.full(bg_cfg.total, bg_cfg.inclination)
    with (RESULTS / "walker_background.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["planes", "phasing", "min_sep_km", "pairs_below_threshold"])
        for phasing in range(bg_cfg.planes):
            r, m = rules.walker(bg_cfg.total, bg_cfg.planes, phasing)
            a = screen.pairwise_alpha(r, m, inc_bg)
            w.writerow(
                [
                    bg_cfg.planes,
                    phasing,
                    float(miss_distance(jnp.min(a), s.radius)) / 1e3,
                    int(screen.count_below(a, s.threshold_angle)),
                ]
            )

    bg = background(s)
    t = s.operator.n_max
    inc_op = jnp.full(t, s.operator.inclination)
    rows = []
    for planes in divisors(t):
        for phasing in range(planes):
            r, m = rules.walker(t, planes, phasing)
            own = screen.pairwise_alpha(r, m, inc_op)
            cross = screen.candidate_scores(r, m, inc_op, bg.raan, bg.m0, bg.inc)
            rows.append(
                {
                    "planes": planes,
                    "phasing": phasing,
                    "own_min_km": float(miss_distance(jnp.min(own), s.radius)) / 1e3,
                    "own_pairs_below": int(screen.count_below(own, s.threshold_angle)),
                    "cross_min_km": float(miss_distance(jnp.min(cross), s.radius)) / 1e3,
                    "cross_sats_below": int(jnp.sum(cross < s.threshold_angle)),
                }
            )
        print(f"P={planes} done")
    with (RESULTS / "walker_search.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    # Operational practicality: every extra plane needs its own launch or a costly
    # plane change. Take the fewest planes whose own separation is within 1% of the best.
    top = max(r["own_min_km"] for r in rows)
    near = [r for r in rows if r["own_min_km"] >= 0.99 * top]
    best = min(near, key=lambda r: (r["planes"], -r["own_min_km"]))
    best = {**best, "global_best_own_min_km": top}
    WALKER_BEST.write_text(json.dumps(best, indent=2))
    print("best", best)


if __name__ == "__main__":
    main()
