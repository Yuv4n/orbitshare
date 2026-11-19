"""Experiment B: propagate each rule's final configuration in cascade with J2
and measure how conjunctions and inter-operator geometry evolve.

Requires cascade (conda-forge `cascade`, or `pip install esa-cascade` on
Linux/Colab). Everything else is NumPy so this file runs standalone on Colab.

Outputs: results/exp_b_conj_<rule>.csv, results/exp_b_geometry_<rule>.csv
Run:     python experiments/exp_b_drift.py --rule greedy_maximin

Check before trusting results (API details taken from the cascade docs and
examples, verify against the version you install):
  * csc.sim constructor arguments and SI units, as in the "One week of LEO" example
  * csc.dynamics.simple_earth flags, and whether drag=True needs `pars` (BSTAR)
  * the field names of sim.conjunctions ("i", "j", "time", "dist")
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

MU = 3.986004418e14
SAT_RADIUS_M = 2.0  # collision radius per object; collisions are disabled anyway
RESULTS = Path(__file__).resolve().parents[1] / "results"


def circular_states(radius: float, raan: NDArray, u: NDArray, inc: NDArray) -> NDArray:
    """(N, 7) cascade state rows [x, y, z, vx, vy, vz, r] for circular orbits."""
    cO, sO, ci, si = np.cos(raan), np.sin(raan), np.cos(inc), np.sin(inc)
    cu, su = np.cos(u), np.sin(u)
    pos = radius * np.stack([cO * cu - sO * su * ci, sO * cu + cO * su * ci, su * si], axis=1)
    v = np.sqrt(MU / radius)
    vel = v * np.stack([-cO * su - sO * cu * ci, -sO * su + cO * cu * ci, cu * si], axis=1)
    return np.hstack([pos, vel, np.full((len(raan), 1), SAT_RADIUS_M)])


def elements_from_states(state: NDArray) -> tuple[NDArray, NDArray, NDArray]:
    """(raan, u, inc) from Cartesian rows, valid for near-circular orbits."""
    r, v = state[:, :3], state[:, 3:6]
    h = np.cross(r, v)
    inc = np.arccos(h[:, 2] / np.linalg.norm(h, axis=1))
    raan = np.mod(np.arctan2(h[:, 0], -h[:, 1]), 2 * np.pi)
    x = r[:, 0] * np.cos(raan) + r[:, 1] * np.sin(raan)
    y = (-r[:, 0] * np.sin(raan) + r[:, 1] * np.cos(raan)) * np.cos(inc) + r[:, 2] * np.sin(inc)
    return raan, np.mod(np.arctan2(y, x), 2 * np.pi), inc


def load_configuration(rule: str) -> tuple[NDArray, NDArray, NDArray, int]:
    """Return (raan, m0, inc, n_operator) for operator + background.

    TODO: produce these with slotscreen (exp_a's deploy() and background()) and
    save to results/config_<rule>.npz, so this script needs no JAX on Colab.
    """
    data = np.load(RESULTS / f"config_{rule}.npz")
    return data["raan"], data["m0"], data["inc"], int(data["n_operator"])


def run(rule: str, radius: float, days: float, drag: bool, threshold: float, ct: float) -> None:
    import cascade as csc

    raan, m0, inc, n_op = load_configuration(rule)
    state = circular_states(radius, raan, m0, inc)
    dyn = csc.dynamics.simple_earth(J2=True, J3=False, J4=False, C22S22=False,
                                    sun=False, moon=False, SRP=False, drag=drag)
    sim = csc.sim(state, ct, dyn=dyn, conj_thresh=threshold, min_coll_radius=float("inf"))

    geometry_rows = []
    for day in range(1, int(days) + 1):
        outcome = sim.propagate_until(day * 86400.0)
        if outcome != csc.outcome.time_limit:
            raise RuntimeError(f"day {day}: stopped with {outcome}; handle reentry or collisions")
        r_raan, r_u, _ = elements_from_states(np.asarray(sim.state))
        geometry_rows.append({
            "day": day,
            "mean_raan_op": float(np.angle(np.mean(np.exp(1j * r_raan[:n_op])))),
            "mean_raan_bg": float(np.angle(np.mean(np.exp(1j * r_raan[n_op:])))),
            "mean_u_op": float(np.angle(np.mean(np.exp(1j * r_u[:n_op])))),
            "mean_u_bg": float(np.angle(np.mean(np.exp(1j * r_u[n_op:])))),
        })
        print(f"{rule}: day {day} done, {len(sim.conjunctions)} conjunctions so far")

    conj = sim.conjunctions
    with (RESULTS / f"exp_b_conj_{rule}.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time_s", "dist_m", "i", "j", "kind"])
        for c in conj:
            i, j = int(c["i"]), int(c["j"])
            kind = "intra" if (i < n_op and j < n_op) else ("background" if (i >= n_op and j >= n_op) else "inter")
            w.writerow([float(c["time"]), float(c["dist"]), i, j, kind])
    with (RESULTS / f"exp_b_geometry_{rule}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(geometry_rows[0]))
        w.writeheader()
        w.writerows(geometry_rows)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--rule", required=True)
    p.add_argument("--altitude-km", type=float, default=550.0)
    p.add_argument("--days", type=float, default=30.0)
    p.add_argument("--drag", action="store_true")
    p.add_argument("--threshold-m", type=float, default=5000.0)
    p.add_argument("--ct", type=float, default=135.0)
    a = p.parse_args()
    run(a.rule, 6378137.0 + 1e3 * a.altitude_km, a.days, a.drag, a.threshold_m, a.ct)


if __name__ == "__main__":
    main()
