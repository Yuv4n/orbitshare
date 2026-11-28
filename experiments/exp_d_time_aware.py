"""Experiment D: place satellites to delay the first cross-operator conjunction.

Greedy maximin (the committed result of Experiment A) maximises the separation at
placement, which secular J2 drift consumes within about two hours. The time-aware
rule (`orbitshare.timeaware`) instead scores each candidate by its predicted time to
first conjunction with the background, along the mean-element drift, and takes
candidates in order of that time subject to a minimum separation within the operator's
own constellation.

The prediction uses the threshold plus a screening margin (`screening_margin_km`):
the closed form describes mean elements, and J2 short-period terms move a satellite by
roughly 10 km, so a pair the model says is 10 km apart can be closer than 5 km.
experiments/calibrate_margin.py measures the margin that makes the prediction hold.

For the one candidate pool (R2, seed 0, 2^18 points) and each own-clearance in
configs/scenario.toml this records, for the 1,000 selected satellites:
    * the predicted time to first conjunction at the screening distance (minimum,
      10th percentile, median) and at the plain 5 km threshold;
    * the operator's own minimum separation and the minimum separation to the
      background at t = 0;
and the same predictions for the five committed rules (results/config_<rule>.npz).
The configurations are saved as results/config_time_aware_<clearance>km.npz so that
first_conjunction.py and exp_b_drift.py can propagate them in cascade.

Outputs: results/exp_d_time_aware.csv, results/config_time_aware_<c>km.npz
Run:     python experiments/exp_d_time_aware.py
"""

from __future__ import annotations

import csv
import time

import jax
import jax.numpy as jnp
import numpy as np

from common import RESULTS, background, save_configuration
from orbitshare import scenario, timeaware
from orbitshare.separation import alpha_min_asin


def separations_km(raan: np.ndarray, m0: np.ndarray, s: scenario.Scenario, bg) -> tuple[float, float]:  # type: ignore[no-untyped-def]
    """(own minimum, minimum to background) separation in km at t = 0."""
    r, m = jnp.asarray(raan), jnp.asarray(m0)
    inc = jnp.full(len(raan), s.operator.inclination)
    own = np.array(alpha_min_asin(r[:, None] - r[None, :], m[:, None] - m[None, :], inc[:, None], inc[None, :]))
    np.fill_diagonal(own, np.inf)
    inc_op = s.operator.inclination
    d_raan, d_m0 = r[:, None] - bg.raan[None, :], m[:, None] - bg.m0[None, :]
    cross = np.asarray(alpha_min_asin(d_raan, d_m0, inc_op, bg.inc[None, :]))
    km = lambda a: 2.0 * s.radius * np.sin(a / 2.0) / 1e3  # noqa: E731
    return float(km(own.min())), float(km(cross.min()))


def summary(tau: np.ndarray, plain: np.ndarray) -> dict[str, float]:
    """`tau`: time to first conjunction at the screening distance (what the rule maximises);
    `plain`: the same at the 5 km threshold."""
    h = tau / 3600.0
    return {
        "screened_first_h": float(h.min()),
        "screened_p10_h": float(np.percentile(h, 10)),
        "screened_median_h": float(np.median(h)),
        "plain_first_h": float(plain.min() / 3600.0),
        "plain_median_h": float(np.median(plain) / 3600.0),
    }


def main() -> None:
    s = scenario.load()
    bg = background(s)
    thr, inc, horizon = s.threshold_angle, s.operator.inclination, s.time_aware.horizon
    screen = s.chord_angle(s.threshold + s.time_aware.screening_margin)
    n = s.operator.n_max
    rows = []

    for rule in s.rule_names:  # the committed placements, scored by the same model
        data = np.load(RESULTS / f"config_{rule}.npz")
        n_op = int(data["n_operator"])
        raan, m0 = data["raan"][:n_op], data["m0"][:n_op]
        score = [
            timeaware.first_conjunction_times(
                jnp.asarray(raan), jnp.asarray(m0), inc, bg.raan, bg.m0, bg.inc, s.radius, angle, horizon
            )
            for angle in (screen, thr)
        ]
        own, cross = separations_km(raan, m0, s, bg)
        rows.append(
            {
                "rule": rule,
                "own_clearance_km": float("nan"),
                "own_min_km": own,
                "cross_min_km": cross,
                "fill_seconds": float("nan"),
                **summary(*score),
            }
        )
        print(rows[-1], flush=True)

    key = jax.random.PRNGKey(0)
    step = timeaware.time_step(s.radius, inc, np.asarray(bg.inc), screen)
    t0 = time.perf_counter()
    cand_raan, cand_m0, pool_tau = timeaware.score_pool(
        key, inc, bg.raan, bg.m0, bg.inc, s.radius, screen, horizon, s.pool_size
    )
    score_seconds = time.perf_counter() - t0
    print(f"scored {s.pool_size} candidates in {score_seconds:.1f}s; grid step {step:.0f}s", flush=True)

    for clearance in s.time_aware.own_clearances:
        t0 = time.perf_counter()
        raan, m0, tau = timeaware.select_time_aware(
            cand_raan, cand_m0, pool_tau, inc, n, s.chord_angle(clearance), horizon, step
        )
        seconds = time.perf_counter() - t0 + score_seconds
        raan_np, m0_np = np.asarray(raan), np.asarray(m0)
        plain = timeaware.first_conjunction_times(raan, m0, inc, bg.raan, bg.m0, bg.inc, s.radius, thr, horizon)
        own, cross = separations_km(raan_np, m0_np, s, bg)
        label = f"time_aware_{clearance / 1e3:g}km"
        rows.append(
            {
                "rule": label,
                "own_clearance_km": clearance / 1e3,
                "own_min_km": own,
                "cross_min_km": cross,
                "fill_seconds": seconds,
                **summary(tau, plain),
            }
        )
        save_configuration(RESULTS / f"config_{label}.npz", raan, m0, s, bg)
        print(rows[-1], flush=True)

    with (RESULTS / "exp_d_time_aware.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
