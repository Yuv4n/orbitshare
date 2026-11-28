"""Experiment E: collision-probability indicators for each insertion rule.

Counting pairs under a 5 km threshold treats a 4.9 km miss like a 50 m one. The
probability of collision (`orbitshare.collision`) does not: for an assumed isotropic
position uncertainty sigma and hard-body radius hbr (configs/scenario.toml) it falls
as exp(-miss^2 / 2 sigma^2). For each committed configuration this computes, two ways:

Analytic (closed form, no propagation)
  * persistent pairs, within the operator's own constellation: both satellites drift
    together, so a pair's miss distance repeats at every encounter (two per orbit).
    Expected collisions over `--days` = encounters x sum of Pc over pairs; also the
    largest per-encounter Pc and the number of pairs above the action threshold;
  * sweeping pairs, operator against background: the relative phase winds through every
    value, so expected collisions are found by integrating the Pc along each pair's
    secular drift (`orbitshare.exposure`), over the first day and over `--days`; the
    phase-averaged value (`collision.phase_averaged_pc`) is reported for comparison.

Cascade (propagation, J2 only)
  * the same expectation summed over every conjunction cascade detects (within
    20 km) in `--days` days from mean-element states: sum of Pc(distance) over events.

Both use the same assumed sigma and hbr; they are indicators for comparing placements,
not predictions of collision rates (real covariances are anisotropic and change by
object and by day).

The two do not agree in absolute terms, and results/exp_e_short_period.csv records why. The
closed form describes mean elements; J2 short-period terms displace each satellite by
kilometres, and the displacement differs between two satellites at different points of their
orbits. A pair the closed form puts 2 m apart is typically thousands of metres apart in cascade.
While sigma is much smaller than that displacement, the plain closed-form Pc overstates the
probability, because it sets the crossing miss to zero; cascade's sum then barely depends on
sigma (results/exp_e_sigma.csv). Averaging the Pc over the displacement widens sigma to
sqrt(sigma^2 + model_sigma^2), which is what the `with_model_error` column uses; model_sigma
(configs/scenario.toml) is the one fitted number here, calibrated on greedy at sigma = 100 m
and tested against the other rules and against sigma = 10 m and 1 km. It applies to pairs
whose geometry is not shared; satellites that move together share the displacement.

Inputs:  results/config_<rule>.npz
Outputs: results/exp_e_collision.csv, results/exp_e_sigma.csv, results/exp_e_short_period.csv
Run:     python experiments/exp_e_collision.py [--days 30] [--rules ...] [--no-cascade]
"""

from __future__ import annotations

import argparse
import csv

import jax.numpy as jnp
import numpy as np
from exp_b_drift import RESULTS
from exp_c_shells import run as run_cascade

from orbitshare import collision, exposure, scenario
from orbitshare.drift import relative_drift
from orbitshare.separation import alpha_min_asin, miss_distance


def analytic(
    rule: str, s: scenario.Scenario, days: float, sigma: float, hbr: float, model_sigma: float | None = None
) -> dict[str, float]:
    data = np.load(RESULTS / f"config_{rule}.npz")
    n_op = int(data["n_operator"])
    raan, m0 = jnp.asarray(data["raan"]), jnp.asarray(data["m0"])
    inc_op, inc_bg = s.operator.inclination, s.background.inclination
    horizon = days * 86400.0

    inc = jnp.full(n_op, inc_op)
    own_raan, own_m0 = raan[:n_op], m0[:n_op]
    d_raan_own, d_m0_own = own_raan[:, None] - own_raan[None, :], own_m0[:, None] - own_m0[None, :]
    a_own = alpha_min_asin(d_raan_own, d_m0_own, inc[:, None], inc[None, :])
    pc_own = np.asarray(collision.pc_isotropic(miss_distance(a_own, s.radius), sigma, hbr))
    pc_own = np.triu(pc_own, 1)
    n_enc = collision.encounters(s.radius, horizon)

    d_raan = raan[:n_op, None] - raan[None, n_op:]
    d_m0 = m0[:n_op, None] - m0[None, n_op:]
    w_raan, w_u = relative_drift(s.radius, inc_op, inc_bg)
    args = (d_raan, d_m0, w_raan, w_u, inc_op, inc_bg, s.radius, sigma, hbr)
    along = np.asarray(exposure.expected_collisions(*args, 0.0, horizon))
    first_day = np.asarray(exposure.expected_collisions(*args, 0.0, 86400.0))
    k = collision.pair_k(d_raan, inc_op, inc_bg)
    averaged = n_enc * float(jnp.sum(collision.phase_averaged_pc(k, sigma, hbr, s.radius)))
    model_sigma = s.collision.model_sigma if model_sigma is None else model_sigma
    sigma_eff = float(collision.effective_sigma(sigma, model_sigma))
    args_eff = (d_raan, d_m0, w_raan, w_u, inc_op, inc_bg, s.radius, sigma_eff, hbr)
    calibrated = float(exposure.expected_collisions(*args_eff, 0.0, horizon).sum())
    return {
        "intra_expected": n_enc * float(pc_own.sum()),
        "intra_max_pc": float(pc_own.max()),
        "intra_pairs_above_action": int((pc_own > s.collision.pc_action).sum()),
        "intra_pairs_above_1e-7": int((pc_own > 1e-7).sum()),
        "cross_expected": float(along.sum()),
        "cross_expected_first_day": float(first_day.sum()),
        "cross_expected_phase_averaged": averaged,
        "cross_expected_with_model_error": calibrated,
    }


def short_period_table(rule: str, s: scenario.Scenario, closest: int = 40) -> list[dict[str, float]]:
    """For the operator pairs the closed form puts closest (within one constellation): the closed-form
    miss distance at t = 0 and the smallest distance cascade sees in one day from mean-element states."""
    import cascade as csc
    from exp_b_drift import load_configuration, mean_element_states

    raan, u, inc, n_op = load_configuration(rule)
    u = u + 1e-9
    dyn = csc.dynamics.simple_earth(J2=True, J3=False, J4=False, C22S22=False, drag=False)
    sim = csc.sim(
        mean_element_states(s.radius, raan, u, inc, dyn, s.collisional_timestep),
        s.collisional_timestep,
        dyn=dyn,
        conj_thresh=50e3,
        min_coll_radius=float("inf"),
    )
    sim.propagate_until(86400.0)
    c = sim.conjunctions
    i, j = c["i"].astype(np.int64), c["j"].astype(np.int64)
    keep = (i < n_op) & (j < n_op)
    pairs: dict[tuple[int, int], float] = {}
    for a, b, d in zip(i[keep].tolist(), j[keep].tolist(), np.asarray(c["dist"])[keep].tolist(), strict=True):
        key = (min(a, b), max(a, b))
        pairs[key] = min(d, pairs.get(key, float("inf")))
    keys = list(pairs)
    a, b = np.array([k[0] for k in keys]), np.array([k[1] for k in keys])
    alpha = alpha_min_asin(raan[a] - raan[b], u[a] - u[b], inc[a], inc[b])
    closed = np.asarray(miss_distance(alpha, s.radius))
    order = np.argsort(closed)[:closest]
    return [
        {"rule": rule, "closed_form_miss_m": float(closed[k]), "cascade_min_distance_m": pairs[keys[k]]} for k in order
    ]


def main() -> None:
    s = scenario.load()
    p = argparse.ArgumentParser()
    p.add_argument("--days", type=int, default=30)
    p.add_argument("--rules", nargs="+", default=list(s.rule_names))
    p.add_argument("--sigmas", type=float, nargs="+", default=[10.0, 100.0, 1000.0])
    p.add_argument("--no-cascade", action="store_true")
    p.add_argument("--out", default="exp_e_collision")
    a = p.parse_args()
    sigma, hbr = s.collision.sigma, s.collision.hbr

    rows, cascade = [], {}
    for rule in a.rules:
        row: dict[str, float | str] = {"rule": rule, "sigma_m": sigma, "hbr_m": hbr, "days": a.days}
        row.update({f"analytic_{k}": v for k, v in analytic(rule, s, a.days, sigma, hbr).items()})
        if not a.no_cascade:
            _, summary = run_cascade(
                0.0,
                s.radius,
                a.days,
                20e3,
                s.threshold,
                s.collisional_timestep,
                rule,
                1800.0,
                sigma,
                hbr,
                extra_sigmas=tuple(a.sigmas),
            )
            cascade[rule] = summary
            row.update(
                {
                    "cascade_intra_expected": summary["expected_collisions_intra"],
                    "cascade_intra_lo": summary["expected_collisions_intra_lo"],
                    "cascade_intra_hi": summary["expected_collisions_intra_hi"],
                    "cascade_inter_expected": summary["expected_collisions_inter"],
                    "cascade_inter_lo": summary["expected_collisions_inter_lo"],
                    "cascade_inter_hi": summary["expected_collisions_inter_hi"],
                    "cascade_max_pc_intra": summary["max_pc_intra"],
                    "cascade_max_pc_inter": summary["max_pc_inter"],
                    "cascade_intra_pairs": summary["intra_pairs_total"],
                    "cascade_inter_pairs": summary["inter_pairs_total"],
                }
            )
        rows.append(row)
        print(row, flush=True)
    with (RESULTS / f"{a.out}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    sensitivity = []  # how the indicators scale with the assumed uncertainty, closed form beside cascade
    for rule in [r for r in ("random", "greedy_maximin") if r in a.rules]:
        for sg in a.sigmas:
            row = {"rule": rule, "sigma_m": sg, "hbr_m": hbr, "days": a.days, **analytic(rule, s, a.days, sg, hbr)}
            if rule in cascade:
                for kind in ("intra", "inter"):
                    suffix = "" if sg == sigma else f"_sigma{sg:g}"
                    for part, name in (("", "expected"), ("_lo", "lo"), ("_hi", "hi")):
                        row[f"cascade_{kind}_{name}"] = cascade[rule][f"expected_collisions_{kind}{suffix}{part}"]
            sensitivity.append(row)
    with (RESULTS / f"{a.out.replace('collision', 'sigma')}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sensitivity[0]))
        w.writeheader()
        w.writerows(sensitivity)

    if not a.no_cascade and a.out == "exp_e_collision":
        table = short_period_table("random", s)
        with (RESULTS / f"{a.out.replace('collision', 'short_period')}.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(table[0]))
            w.writeheader()
            w.writerows(table)


if __name__ == "__main__":
    main()
