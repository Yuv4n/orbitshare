"""Experiment D, held out: does the time-aware screening margin transfer to other inclinations?

The 20 km screening margin of the time-aware rule (`orbitshare.timeaware`) was calibrated in cascade on
one scenario (background 53 degrees, operator 70 degrees; experiments/calibrate_margin.py). Here the
margin and the own clearance are fixed at their values from configs/scenario.toml and the rule is run on
the scenarios of `[time_aware.holdout.*]`, which change the inclinations and keep the 550 km shell, the
500/20/2 Walker background and the 5 km threshold. For each scenario, greedy maximin and the time-aware
rule are placed (1,000 satellites, seed 0, 2^18-point pool) and propagated in cascade under J2 from
mean-element states; the first cross-operator conjunction is compared with the prediction.

Output: results/exp_d_holdout.csv
Run:    python experiments/exp_d_holdout.py [--hours 16]
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import math

import jax
import jax.numpy as jnp
import numpy as np
from exp_d_time_aware import separations_km
from first_conjunction import first_times

from common import RESULTS, background
from orbitshare import rules, scenario, timeaware


def main() -> None:
    s0 = scenario.load()
    p = argparse.ArgumentParser()
    p.add_argument("--hours", type=float, default=16.0)
    p.add_argument("--step-minutes", type=float, default=10.0)
    p.add_argument("--clearance-km", type=float, default=50.0)
    a = p.parse_args()
    rows = []
    for hold in s0.time_aware.holdouts:
        s = dataclasses.replace(
            s0,
            background=dataclasses.replace(s0.background, inclination=hold.background_inclination),
            operator=dataclasses.replace(s0.operator, inclination=hold.operator_inclination),
        )
        bg = background(s)
        inc, n, horizon = s.operator.inclination, s.operator.n_max, s.time_aware.horizon
        thr = s.threshold_angle
        screen = s.chord_angle(s.threshold + s.time_aware.screening_margin)
        key = jax.random.PRNGKey(0)
        placements = {}
        placements["greedy_maximin"] = rules.greedy_maximin(key, n, inc, bg, s.pool_size)
        raan, m0, _ = timeaware.greedy_time_aware(
            key,
            n,
            inc,
            bg.raan,
            bg.m0,
            bg.inc,
            s.radius,
            screen,
            horizon,
            s.chord_angle(1e3 * a.clearance_km),
            s.pool_size,
        )
        placements["time_aware"] = (raan, m0)
        for rule, (raan, m0) in placements.items():
            raan_np, m0_np = np.asarray(raan), np.asarray(m0)
            pred = [
                timeaware.first_conjunction_times(
                    jnp.asarray(raan_np), jnp.asarray(m0_np), inc, bg.raan, bg.m0, bg.inc, s.radius, angle, horizon
                )
                for angle in (screen, thr)
            ]
            config = (
                np.concatenate([raan_np, np.asarray(bg.raan)]),
                np.concatenate([m0_np, np.asarray(bg.m0)]),
                np.concatenate([np.full(n, inc), np.asarray(bg.inc)]),
                n,
            )
            measured = first_times(
                hold.name, s.radius, a.hours, 60.0 * a.step_minutes, s.threshold, s.collisional_timestep, config
            )
            own, cross = separations_km(raan_np, m0_np, s, bg)
            cascade_h = measured["inter_cascade_first_h"]
            screened_h = float(pred[0].min() / 3600.0)
            rows.append(
                {
                    "scenario": hold.name,
                    "background_deg": math.degrees(hold.background_inclination),
                    "operator_deg": math.degrees(hold.operator_inclination),
                    "rule": rule,
                    "own_min_km": own,
                    "cross_min_km": cross,
                    "predicted_screened_first_h": screened_h,
                    "predicted_plain_first_h": float(pred[1].min() / 3600.0),
                    "cascade_first_inter_h": cascade_h,
                    "cascade_first_intra_h": measured["intra_cascade_first_h"],
                    "relative_error": (screened_h - cascade_h) / cascade_h if cascade_h == cascade_h else float("nan"),
                }
            )
            print(rows[-1], flush=True)
    with (RESULTS / "exp_d_holdout.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
