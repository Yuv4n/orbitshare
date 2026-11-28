"""Validate the first-order short-period correction against cascade.

Fifty satellites (25 at 70 degrees, 25 at 53 degrees, random node and phase, seed 0) start on osculating
circles of the mean-element-matched radius used throughout (`exp_b_drift.mean_element_states`). They
are propagated for one day under J2 and their cascade positions are compared, every `--step-minutes`,
with two models:

  uncorrected  the circular orbit with the starting elements taken as mean elements, advanced with the
               secular rates of `orbitshare.drift`;
  corrected    `orbitshare.shortperiod`: mean elements and mean eccentricity vector from the osculating
               circle, advanced with the secular rates, plus the first-order periodic displacement.

Output: results/shortperiod_validation.csv (one row per model and inclination: RMS, 95th percentile and
maximum position error in metres, and the ratio of uncorrected to corrected RMS).
Run:    python experiments/validate_shortperiod.py
"""

from __future__ import annotations

import argparse
import csv

import cascade as csc
import jax.numpy as jnp
import numpy as np
from exp_b_drift import R_EARTH, RESULTS, mean_element_states

from orbitshare import shortperiod


def run(radius: float, hours: float, step_minutes: float, ct: float, seed: int = 0, n_per: int = 25):
    rng = np.random.default_rng(seed)
    inc = np.concatenate([np.full(n_per, np.radians(70.0)), np.full(n_per, np.radians(53.0))])
    raan = rng.uniform(0, 2 * np.pi, 2 * n_per)
    u = rng.uniform(0, 2 * np.pi, 2 * n_per) + 1e-9
    dyn = csc.dynamics.simple_earth(J2=True, J3=False, J4=False, C22S22=False, drag=False)
    state = mean_element_states(radius, raan, u, inc, dyn, ct)
    r0 = np.linalg.norm(state[:, :3], axis=1)
    sim = csc.sim(state, ct, dyn=dyn)
    times = np.arange(step_minutes * 60.0, hours * 3600.0 + 1.0, step_minutes * 60.0)
    mean0 = shortperiod.from_osculating_circular(jnp.asarray(raan), jnp.asarray(u), jnp.asarray(inc), jnp.asarray(r0))
    err = {"uncorrected": [], "corrected": []}
    for t in times:
        sim.propagate_until(float(t))
        truth = np.asarray(sim.state)[:, :3]
        err["corrected"].append(
            np.linalg.norm(np.asarray(shortperiod.position(shortperiod.advance(mean0, t))) - truth, axis=1)
        )
        pos = shortperiod.position_uncorrected(jnp.asarray(raan), jnp.asarray(u), jnp.asarray(inc), radius, t)
        err["uncorrected"].append(np.linalg.norm(np.asarray(pos) - truth, axis=1))
    return {k: np.array(v) for k, v in err.items()}, inc


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--altitude-km", type=float, default=550.0)
    p.add_argument("--hours", type=float, default=24.0)
    p.add_argument("--step-minutes", type=float, default=10.0)
    p.add_argument("--ct", type=float, default=135.0)
    a = p.parse_args()
    err, inc = run(R_EARTH + 1e3 * a.altitude_km, a.hours, a.step_minutes, a.ct)
    rows = []
    for label, mask in (
        ("70 deg", np.isclose(inc, np.radians(70.0))),
        ("53 deg", np.isclose(inc, np.radians(53.0))),
        ("both", np.ones_like(inc, dtype=bool)),
    ):
        rms = {m: float(np.sqrt(np.mean(err[m][:, mask] ** 2))) for m in err}
        for model in ("uncorrected", "corrected"):
            e = err[model][:, mask]
            rows.append(
                {
                    "inclination": label,
                    "model": model,
                    "rms_m": rms[model],
                    "p95_m": float(np.percentile(e, 95)),
                    "max_m": float(e.max()),
                    "rms_reduction": rms["uncorrected"] / rms[model],
                }
            )
            print(rows[-1], flush=True)
    with (RESULTS / "shortperiod_validation.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
