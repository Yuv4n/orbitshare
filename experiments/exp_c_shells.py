"""Experiment C: separate the two operators by altitude instead of by phase.

Experiment B shows that two populations at one altitude cannot be kept apart by
phasing: their relative phase drifts through every value. Two circular orbits of
radii r1 and r2 can never come closer than |r1 - r2| (the triangle inequality, and
the bound is attained), so a radial gap above the threshold forbids a conjunction
outright. What the bound ignores is the radial wobble of J2 (short-period terms of
a few kilometres), which narrows the gap. This experiment measures how much.

The operator's 1,000 satellites keep the angular placement of the committed greedy
configuration (results/config_greedy_maximin.npz) and are raised by each gap in
configs/scenario.toml above the background shell. Both populations start from
mean-element states (equal mean semi-major axis within each shell) and are
propagated in cascade under J2 for `days` days, with conjunctions detected at
`--detect-km` so that the smallest inter-shell distance is measured and not only
counted.

Per day it records, for the operator-background and operator-operator pairs:
distinct pairs and events closer than the 5 km threshold, the smallest distance seen,
and the smallest radial clearance min(r_operator) - max(r_background) sampled every
`--sample-minutes`. It also sums the isotropic small-disc Pc (`orbitshare.collision`,
assumed sigma and hard-body radius from the scenario) over every detected event: the
expected number of collisions of the realised trajectories.

Outputs: results/exp_c_shells.csv (per gap per day), results/exp_c_shells_summary.csv
Run:     python experiments/exp_c_shells.py [--days 30] [--gaps-km 0 5 10]
"""

from __future__ import annotations

import argparse
import csv

import numpy as np
from exp_b_drift import RESULTS, load_configuration, mean_element_states
from numpy.typing import NDArray

from orbitshare import scenario
from orbitshare.collision import pc_isotropic


def distinct_pairs(i: NDArray, j: NDArray, mask: NDArray) -> set[tuple[int, int]]:
    return {(min(a, b), max(a, b)) for a, b in zip(i[mask].tolist(), j[mask].tolist(), strict=True)}


def build_states(gap: float, radius: float, dyn: object, ct: float, rule: str) -> tuple[NDArray, int]:
    raan, u, inc, n_op = load_configuration(rule)
    u = u + 1e-9
    op = mean_element_states(radius + gap, raan[:n_op], u[:n_op], inc[:n_op], dyn, ct)
    bg = mean_element_states(radius, raan[n_op:], u[n_op:], inc[n_op:], dyn, ct)
    return np.vstack([op, bg]), n_op


def run(
    gap: float,
    radius: float,
    days: int,
    detect: float,
    threshold: float,
    ct: float,
    rule: str,
    sample_s: float,
    sigma: float,
    hbr: float,
    extra_sigmas: tuple[float, ...] = (),
) -> tuple[list[dict[str, float]], dict[str, float]]:
    import cascade as csc

    dyn = csc.dynamics.simple_earth(J2=True, J3=False, J4=False, C22S22=False, drag=False)
    state, n_op = build_states(gap, radius, dyn, ct, rule)
    sim = csc.sim(state, ct, dyn=dyn, conj_thresh=detect, min_coll_radius=float("inf"))
    rows: list[dict[str, float]] = []
    first_inter = float("nan")
    all_inter: set[tuple[int, int]] = set()
    all_intra: set[tuple[int, int]] = set()
    clearance = float("inf")
    extra = {(kind, sg): 0.0 for kind in ("inter", "intra") for sg in extra_sigmas}
    totals = {"pc_inter": 0.0, "pc_intra": 0.0, "pc_inter_max": 0.0, "pc_intra_max": 0.0, "min_inter": float("inf")}
    for day in range(1, days + 1):
        for t in np.arange((day - 1) * 86400.0 + sample_s, day * 86400.0 + 1.0, sample_s):
            sim.propagate_until(float(t))
            r = np.linalg.norm(np.asarray(sim.state)[:, :3], axis=1)
            clearance = min(clearance, float(r[:n_op].min() - r[n_op:].max()))
        c = sim.conjunctions
        i, j = c["i"].astype(np.int64), c["j"].astype(np.int64)
        dist, time = np.asarray(c["dist"], dtype=float), np.asarray(c["time"], dtype=float)
        intra = (i < n_op) & (j < n_op)
        inter = (i < n_op) != (j < n_op)
        close = dist < threshold
        inter_pairs, intra_pairs = distinct_pairs(i, j, inter & close), distinct_pairs(i, j, intra & close)
        all_inter |= inter_pairs
        all_intra |= intra_pairs
        pc = np.asarray(pc_isotropic(dist, sigma, hbr))
        if (inter & close).any() and np.isnan(first_inter):
            first_inter = float(time[inter & close].min()) / 3600.0
        if inter.any():
            totals["min_inter"] = min(totals["min_inter"], float(dist[inter].min()))
            totals["pc_inter_max"] = max(totals["pc_inter_max"], float(pc[inter].max()))
        if intra.any():
            totals["pc_intra_max"] = max(totals["pc_intra_max"], float(pc[intra].max()))
        totals["pc_inter"] += float(pc[inter].sum())
        totals["pc_intra"] += float(pc[intra].sum())
        for sg in extra_sigmas:
            pc_sg = np.asarray(pc_isotropic(dist, sg, hbr))
            extra[("inter", sg)] += float(pc_sg[inter].sum())
            extra[("intra", sg)] += float(pc_sg[intra].sum())
        rows.append(
            {
                "gap_km": gap / 1e3,
                "day": day,
                "inter_pairs": len(inter_pairs),
                "inter_events": int((inter & close).sum()),
                "intra_pairs": len(intra_pairs),
                "intra_events": int((intra & close).sum()),
                "min_inter_km": float(dist[inter].min()) / 1e3 if inter.any() else float("nan"),
                "radial_clearance_km": clearance / 1e3,
                "detected_inter_events": int(inter.sum()),
            }
        )
        sim.reset_conjunctions()
        print(
            f"gap {gap / 1e3:g} km day {day}: inter pairs {len(inter_pairs)}, intra {len(intra_pairs)}, "
            f"radial clearance so far {clearance / 1e3:.2f} km",
            flush=True,
        )
    summary = {
        "gap_km": gap / 1e3,
        "days": days,
        "first_inter_h": first_inter,
        "inter_pairs_total": len(all_inter),
        "intra_pairs_total": len(all_intra),
        "min_inter_km": totals["min_inter"] / 1e3 if np.isfinite(totals["min_inter"]) else float("nan"),
        "min_radial_clearance_km": clearance / 1e3,
        "expected_collisions_inter": totals["pc_inter"],
        "expected_collisions_intra": totals["pc_intra"],
        "max_pc_inter": totals["pc_inter_max"],
        "max_pc_intra": totals["pc_intra_max"],
    }
    for (kind, sg), value in extra.items():
        summary[f"expected_collisions_{kind}_sigma{sg:g}"] = value
    return rows, summary


def main() -> None:
    s = scenario.load()
    p = argparse.ArgumentParser()
    p.add_argument("--gaps-km", type=float, nargs="+", default=[g / 1e3 for g in s.shells.gaps])
    p.add_argument("--days", type=int, default=int(s.shells.days))
    p.add_argument("--rule", default="greedy_maximin", help="angular placement to raise (results/config_<rule>.npz)")
    p.add_argument("--detect-km", type=float, default=20.0)
    p.add_argument("--sample-minutes", type=float, default=30.0)
    p.add_argument("--ct", type=float, default=s.collisional_timestep)
    p.add_argument("--out", default="exp_c_shells")
    a = p.parse_args()
    all_rows, summaries = [], []
    for gap_km in a.gaps_km:
        rows, summary = run(
            1e3 * gap_km,
            s.radius,
            a.days,
            1e3 * a.detect_km,
            s.threshold,
            a.ct,
            a.rule,
            60.0 * a.sample_minutes,
            s.collision.sigma,
            s.collision.hbr,
        )
        all_rows += rows
        summaries.append(summary)
        print(summary, flush=True)
    for name, data in ((a.out, all_rows), (a.out + "_summary", summaries)):
        with (RESULTS / f"{name}.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)


if __name__ == "__main__":
    main()
