"""Calibrate the screening margin of the time-aware rule against cascade.

The time-aware rule (`orbitshare.timeaware`) predicts conjunctions from mean elements,
which ignore J2 short-period terms: a satellite's osculating radius wobbles by several
kilometres and its along-track phase by a few more, so two satellites the closed form puts
`d` apart can be closer than that. The rule therefore screens at threshold + margin. This
script finds the margin empirically: for each margin in configs/scenario.toml it places the
operator with the rule (own clearance 40 km, the same pool as exp_d_time_aware.py), then
propagates the placement in cascade under J2 from mean-element states and records the time of
the first conjunction below the 5 km threshold, against the rule's own prediction.

A margin is adequate when cascade's first conjunction is not earlier than the prediction by
more than the prediction's time-grid step.

Output: results/calibrate_margin.csv
Run:    python experiments/calibrate_margin.py [--hours 14]
"""

from __future__ import annotations

import argparse
import csv

import jax
import numpy as np
from first_conjunction import first_times

from common import RESULTS, background
from orbitshare import scenario, timeaware


def main() -> None:
    s = scenario.load()
    p = argparse.ArgumentParser()
    p.add_argument("--hours", type=float, default=14.0)
    p.add_argument("--step-minutes", type=float, default=10.0)
    p.add_argument("--clearance-km", type=float, default=40.0)
    a = p.parse_args()
    bg = background(s)
    inc, horizon = s.operator.inclination, s.time_aware.horizon
    key = jax.random.PRNGKey(0)
    rows = []
    for margin in s.time_aware.calibration_margins:
        screen = s.chord_angle(s.threshold + margin)
        step = timeaware.time_step(s.radius, inc, np.asarray(bg.inc), screen)
        raan, m0, tau = timeaware.greedy_time_aware(
            key,
            s.operator.n_max,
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
        config = (
            np.concatenate([np.asarray(raan), np.asarray(bg.raan)]),
            np.concatenate([np.asarray(m0), np.asarray(bg.m0)]),
            np.concatenate([np.full(len(raan), inc), np.asarray(bg.inc)]),
            len(raan),
        )
        measured = first_times(
            "calibration", s.radius, a.hours, 60.0 * a.step_minutes, s.threshold, s.collisional_timestep, config
        )
        row = {
            "margin_km": margin / 1e3,
            "own_clearance_km": a.clearance_km,
            "grid_step_h": step / 3600.0,
            "predicted_first_h": float(tau.min() / 3600.0),
            "cascade_first_inter_h": measured["inter_cascade_first_h"],
            "cascade_first_intra_h": measured["intra_cascade_first_h"],
        }
        rows.append(row)
        print(row, flush=True)
    with (RESULTS / "calibrate_margin.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
