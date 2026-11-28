"""Time to the first conjunction, in cascade and in the analytic re-screen.

For each rule, propagate the committed final configuration under J2 from
mean-element states for `--hours` hours and record, for each kind of pair
(within the new constellation, new against existing operator):
    * the time of the first cascade conjunction below the threshold;
    * the first analytic-screen time (closed form on cascade's osculating
      elements, every `--step-minutes`) at which a pair falls below it.

Inputs:  results/config_<rule>.npz (written by exp_a_growth.py)
Output:  results/first_conjunction.csv
Run:     python experiments/first_conjunction.py [--hours 6] [--step-minutes 5]
         [--rules greedy_maximin time_aware_20km ...] [--out first_conjunction_time_aware.csv]
"""

from __future__ import annotations

import argparse
import csv

import numpy as np
from exp_b_drift import (
    R_EARTH,
    RESULTS,
    analytic_screen,
    elements_from_states,
    load_configuration,
    mean_element_states,
)
from numpy.typing import NDArray


def first_times(
    rule: str,
    radius: float,
    hours: float,
    step_s: float,
    threshold: float,
    ct: float,
    config: tuple[NDArray, NDArray, NDArray, int] | None = None,
) -> dict[str, float]:
    import cascade as csc

    raan0, u0, inc, n_op = load_configuration(rule) if config is None else config
    u0 = u0 + 1e-9  # same equator nudge as exp_b_drift
    dyn = csc.dynamics.simple_earth(J2=True, J3=False, J4=False, C22S22=False, drag=False)
    state = mean_element_states(radius, raan0, u0, inc, dyn, ct)
    sim = csc.sim(state, ct, dyn=dyn, conj_thresh=threshold, min_coll_radius=float("inf"))
    analytic_first = {"intra": float("nan"), "inter": float("nan")}
    for step in range(1, int(round(hours * 3600 / step_s)) + 1):
        sim.propagate_until(step * step_s)
        raan, u, inc_now = elements_from_states(np.asarray(sim.state))
        a = analytic_screen(raan, u, inc_now, n_op, radius, threshold)
        for kind in ("intra", "inter"):
            if a[f"analytic_{kind}_pairs"] > 0 and np.isnan(analytic_first[kind]):
                analytic_first[kind] = step * step_s / 3600.0
    c = sim.conjunctions
    i, j = c["i"].astype(np.int64), c["j"].astype(np.int64)
    intra = (i < n_op) & (j < n_op)
    inter = (i < n_op) != (j < n_op)
    out = {}
    for kind, mask in (("intra", intra), ("inter", inter)):
        out[f"{kind}_cascade_first_h"] = float(c["time"][mask].min()) / 3600.0 if mask.any() else float("nan")
        out[f"{kind}_analytic_first_h"] = analytic_first[kind]
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--hours", type=float, default=6.0)
    p.add_argument("--step-minutes", type=float, default=5.0)
    p.add_argument("--altitude-km", type=float, default=550.0)
    p.add_argument("--threshold-m", type=float, default=5000.0)
    p.add_argument("--ct", type=float, default=135.0)
    p.add_argument("--rules", nargs="+", default=["greedy_maximin", "walker", "kronecker", "random", "halton"])
    p.add_argument("--out", default="first_conjunction.csv")
    a = p.parse_args()
    radius = R_EARTH + 1e3 * a.altitude_km
    rows = []
    for rule in a.rules:
        row = {"rule": rule, **first_times(rule, radius, a.hours, 60.0 * a.step_minutes, a.threshold_m, a.ct)}
        rows.append(row)
        print(row, flush=True)
    with (RESULTS / a.out).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
