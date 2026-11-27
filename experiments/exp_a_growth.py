"""Experiment A: separation statistics as the operator fills the shell.

Analytic only. For each rule and seed, place n_max satellites beside the
background, then for every prefix of `record_every` satellites record:
    own (intra-operator) and cross (operator-background) minimum separation,
    and pairs below 1, 5 and 10 km, intra and inter.

Because rules return satellites in insertion order, prefix k is exactly the
constellation after k insertions. The (n, n) and (n, n_bg) separation matrices
are computed once per run and sliced per prefix.

Outputs: results/exp_a.csv, results/exp_a_timing.csv, results/config_<rule>.npz (seed 0)
"""

from __future__ import annotations

import csv
import time

import jax.numpy as jnp
import numpy as np

from common import RESULTS, SEEDED, background, deploy, save_configuration
from slotscreen import scenario, screen
from slotscreen.separation import alpha_min_asin

THRESHOLDS_KM = (1.0, 5.0, 10.0)


def prefix_metrics(raan, m0, s, bg) -> list[dict[str, float]]:  # type: ignore[no-untyped-def]
    n = raan.shape[0]
    inc_op = jnp.full(n, s.operator.inclination)
    own = np.asarray(screen.pairwise_alpha(raan, m0, inc_op))
    cross = np.asarray(alpha_min_asin(raan[:, None] - bg.raan[None, :], m0[:, None] - bg.m0[None, :],
                                      s.operator.inclination, bg.inc[None, :]))
    own_km = 2 * s.radius * np.sin(own / 2) / 1e3
    np.fill_diagonal(own_km, np.inf)  # sin(inf) is nan: restore the diagonal after converting
    cross_km = 2 * s.radius * np.sin(cross / 2) / 1e3
    out = []
    for k in range(s.operator.record_every, n + 1, s.operator.record_every):
        o = own_km[:k, :k]
        c = cross_km[:k]
        row = {"n": k, "own_min_km": float(o.min()) if k > 1 else float("inf"), "cross_min_km": float(c.min())}
        iu = np.triu_indices(k, 1)
        o_pairs = o[iu]
        for t in THRESHOLDS_KM:
            row[f"intra_below_{t:g}km"] = int((o_pairs < t).sum())
            row[f"inter_below_{t:g}km"] = int((c < t).sum())
        out.append(row)
    return out


def main() -> None:
    s = scenario.load()
    bg = background(s)
    RESULTS.mkdir(exist_ok=True)
    fields = ["rule", "seed", "n", "own_min_km", "cross_min_km"] + [
        f"{kind}_below_{t:g}km" for t in THRESHOLDS_KM for kind in ("intra", "inter")
    ]
    with (RESULTS / "exp_a.csv").open("w", newline="") as f, \
         (RESULTS / "exp_a_timing.csv").open("w", newline="") as g:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        timing = csv.writer(g)
        timing.writerow(["rule", "seed", "seconds_including_compile"])
        for rule in s.rule_names:
            seeds = s.seeds if rule in SEEDED else (0,)
            for seed in seeds:
                t0 = time.perf_counter()
                raan, m0 = deploy(rule, seed, s, bg)
                raan.block_until_ready()
                timing.writerow([rule, seed, time.perf_counter() - t0])
                for row in prefix_metrics(raan, m0, s, bg):
                    writer.writerow({"rule": rule, "seed": seed, **row})
                if seed == 0:
                    save_configuration(RESULTS / f"config_{rule}.npz", raan, m0, s, bg)
                print(f"done {rule} seed={seed}", flush=True)


if __name__ == "__main__":
    main()
