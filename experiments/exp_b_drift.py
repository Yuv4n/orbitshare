"""Experiment B: propagate each rule's final configuration in cascade and measure
how its separation from the background decays under J2.

Per counting bin (default one day; --bin-hours for finer), records
  * cascade conjunctions under the threshold, split intra (operator-operator),
    inter (operator-background) and background (background-background):
    distinct pairs and events;
  * the analytic re-screen: osculating (raan, u) of every satellite fed to the
    closed form, giving minimum separations and pairs under the threshold that
    the analytic model predicts for the drifted geometry;
  * the mean change of RAAN and of argument of latitude (minus the Keplerian n t)
    for each operator, tracked per satellite and unwrapped day by day, for
    comparison with orbitshare.drift.

Inputs:  results/config_<rule>.npz (written by exp_a_growth.py; operator rows first)
Outputs: results/exp_b_<model>_<rule>.csv
Run:     python experiments/exp_b_drift.py --rule greedy_maximin [--days 30] [--model j2|full]

Dynamics: model "j2" uses Earth's J2 only (the model behind the analytic drift
rates). Model "full" adds J3, J4 and C22/S22 as a robustness check. Drag is off in
both: every satellite here is identical and at one altitude, so drag mainly
lowers the whole shell together, and it would need per-object ballistic data.
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

MU = 3.986004418e14
R_EARTH = 6378137.0
J2 = 1.08262668e-3
SAT_RADIUS_M = 2.0  # object size; collisions are disabled, so it only labels the particle
RESULTS = Path(__file__).resolve().parents[1] / "results"


def circular_states(radius: float, raan: NDArray, u: NDArray, inc: NDArray) -> NDArray:
    """(N, 7) cascade state rows [x, y, z, vx, vy, vz, size] for circular orbits."""
    c_o, s_o, c_i, s_i = np.cos(raan), np.sin(raan), np.cos(inc), np.sin(inc)
    cu, su = np.cos(u), np.sin(u)
    pos = radius * np.stack([c_o * cu - s_o * su * c_i, s_o * cu + c_o * su * c_i, su * s_i], axis=1)
    v = np.sqrt(MU / radius)
    vel = v * np.stack([-c_o * su - s_o * cu * c_i, -s_o * su + c_o * cu * c_i, cu * s_i], axis=1)
    return np.hstack([pos, vel, np.full((len(raan), 1), SAT_RADIUS_M)])


def mean_element_states(
    radius: float,
    raan: NDArray,
    u: NDArray,
    inc: NDArray,
    dyn: object,
    ct: float,
    iterations: int = 2,
    samples: int = 128,
) -> NDArray:
    """Circular initial states whose MEAN semi-major axis equals `radius`.

    Starting every satellite at the same osculating radius gives mean semi-major
    axes that differ by -(3/2) J2 (R/a)^2 a sin^2 i cos 2u, up to +-8.4 km at 70 deg
    and 550 km. That spreads mean motions and drifts satellites along-track by
    ~20 deg/day. Fix: start at the first-order correction
        r0 = a + (3/2) J2 R^2 / a sin^2 i cos 2u
    (residual ~40 m), then refine numerically: propagate one orbit, average the
    osculating semi-major axis, subtract the error. Two passes leave ~2 cm.
    """
    import cascade as csc

    r0 = radius + 1.5 * J2 * R_EARTH**2 / radius * np.sin(inc) ** 2 * np.cos(2 * u)
    period = 2 * np.pi * np.sqrt(radius**3 / MU)
    for _ in range(iterations):
        state = _circular_states_at(r0, raan, u, inc)
        sim = csc.sim(state, ct, dyn=dyn)
        acc = np.zeros(len(r0))
        for t in np.linspace(period / samples, period, samples):
            sim.propagate_until(t)
            st = np.asarray(sim.state)
            r = np.linalg.norm(st[:, :3], axis=1)
            acc += 1.0 / (2.0 / r - (st[:, 3:6] ** 2).sum(1) / MU)
        r0 = r0 - (acc / samples - radius)
    return _circular_states_at(r0, raan, u, inc)


def _circular_states_at(r0: NDArray, raan: NDArray, u: NDArray, inc: NDArray) -> NDArray:
    """circular_states with a per-satellite radius."""
    unit = circular_states(1.0, raan, u, inc)
    pos = unit[:, :3] * r0[:, None]
    vel = unit[:, 3:6] / np.sqrt(MU) * np.sqrt(MU / r0)[:, None]
    return np.hstack([pos, vel, unit[:, 6:7]])


def elements_from_states(state: NDArray) -> tuple[NDArray, NDArray, NDArray]:
    """Osculating (raan, u, inc) from Cartesian rows; valid for near-circular orbits."""
    r, v = state[:, :3], state[:, 3:6]
    h = np.cross(r, v)
    inc = np.arccos(h[:, 2] / np.linalg.norm(h, axis=1))
    raan = np.mod(np.arctan2(h[:, 0], -h[:, 1]), 2 * np.pi)
    x = r[:, 0] * np.cos(raan) + r[:, 1] * np.sin(raan)
    y = (-r[:, 0] * np.sin(raan) + r[:, 1] * np.cos(raan)) * np.cos(inc) + r[:, 2] * np.sin(inc)
    return raan, np.mod(np.arctan2(y, x), 2 * np.pi), inc


def alpha_np(d_raan: NDArray, d_m0: NDArray, i1: NDArray, i2: NDArray) -> NDArray:
    """Closed-form minimum separation (half-angle form), NumPy, so Colab needs no JAX."""
    half = d_raan / 2.0
    y = -np.sin(half) * np.cos((i1 + i2) / 2.0)
    x = np.cos(half) * np.cos((i1 - i2) / 2.0)
    phi = np.arctan2(y, x)
    k = np.minimum(np.hypot(x, y), 1.0)
    out: NDArray = 2.0 * np.abs(np.arcsin(np.clip(k * np.sin((d_m0 - 2.0 * phi) / 2.0), -1, 1)))
    return out


def wrap(x: NDArray) -> NDArray:
    """Wrap angles to (-pi, pi]."""
    out: NDArray = np.angle(np.exp(1j * x))
    return out


def analytic_screen(raan: NDArray, u: NDArray, inc: NDArray, n_op: int, radius: float, thr: float) -> dict[str, float]:
    a = alpha_np(raan[:, None] - raan[None, :], u[:, None] - u[None, :], inc[:, None], inc[None, :])
    km = 2 * radius * np.sin(a / 2)
    np.fill_diagonal(km, np.inf)
    own, cross = km[:n_op, :n_op], km[:n_op, n_op:]
    return {
        "analytic_own_min_km": float(own.min()) / 1e3,
        "analytic_cross_min_km": float(cross.min()) / 1e3,
        "analytic_intra_pairs": int(np.triu(own < thr, 1).sum()),
        "analytic_inter_pairs": int((cross < thr).sum()),
    }


def load_configuration(rule: str) -> tuple[NDArray, NDArray, NDArray, int]:
    data = np.load(RESULTS / f"config_{rule}.npz")
    return data["raan"], data["m0"], data["inc"], int(data["n_operator"])


def run(
    rule: str,
    radius: float,
    days: float,
    model: str,
    threshold: float,
    ct: float,
    init: str = "mean",
    bin_hours: float = 24.0,
) -> Path:
    import cascade as csc

    raan0, u0, inc, n_op = load_configuration(rule)
    # Nudge every phase by 1e-9 rad (7 mm). A satellite exactly on the equator (z = 0)
    # makes the odd zonal terms (J3: z^3) non-finite in the Taylor recursion at t = 0.
    u0 = u0 + 1e-9
    if model == "j2":
        dyn = csc.dynamics.simple_earth(J2=True, J3=False, J4=False, C22S22=False, drag=False)
    else:
        dyn = csc.dynamics.simple_earth(J2=True, J3=True, J4=True, C22S22=True, drag=False)
    if init == "mean":
        state = mean_element_states(radius, raan0, u0, inc, dyn, ct)
    else:
        state = circular_states(radius, raan0, u0, inc)
    sim = csc.sim(state, ct, dyn=dyn, conj_thresh=threshold, min_coll_radius=float("inf"))

    suffix = ("" if init == "mean" else f"_{init}") + ("" if bin_hours == 24 else f"_{bin_hours:g}h")
    out = RESULTS / f"exp_b_{model}{suffix}_{rule}.csv"
    dt = bin_hours * 3600.0
    rows = [{"hour": 0.0, "seconds": 0.0, **analytic_screen(raan0, u0, inc, n_op, radius, threshold)}]
    n_mean = np.sqrt(MU / radius**3)
    prev_raan, prev_u = raan0.copy(), u0.copy()
    cum_raan = np.zeros_like(raan0)  # unwrapped RAAN change per satellite
    cum_u = np.zeros_like(u0)  # unwrapped (u - n t) change per satellite
    for step in range(1, int(round(days * 24 / bin_hours)) + 1):
        t0 = time.perf_counter()
        outcome = sim.propagate_until(step * dt)
        if outcome != csc.outcome.time_limit:
            raise RuntimeError(f"{rule} step {step}: stopped with {outcome}")
        c = sim.conjunctions
        i, j = c["i"].astype(np.int64), c["j"].astype(np.int64)
        kind = np.where((i < n_op) & (j < n_op), 0, np.where((i >= n_op) & (j >= n_op), 2, 1))
        pairs = {k: {(min(a, b), max(a, b)) for a, b, kk in zip(i, j, kind, strict=True) if kk == k} for k in (0, 1, 2)}
        st = np.asarray(sim.state)
        raan, u, inc_now = elements_from_states(st)
        cum_raan += wrap(raan - prev_raan)
        cum_u += wrap(u - prev_u - n_mean * dt)
        prev_raan, prev_u = raan, u
        rows.append(
            {
                "hour": step * bin_hours,
                "seconds": time.perf_counter() - t0,
                "intra_events": int((kind == 0).sum()),
                "inter_events": int((kind == 1).sum()),
                "background_events": int((kind == 2).sum()),
                "intra_pairs": len(pairs[0]),
                "inter_pairs": len(pairs[1]),
                "background_pairs": len(pairs[2]),
                "min_dist_km": float(c["dist"].min()) / 1e3 if len(c) else float("nan"),
                "raan_change_op_deg": float(np.degrees(cum_raan[:n_op].mean())),
                "raan_change_bg_deg": float(np.degrees(cum_raan[n_op:].mean())),
                "u_extra_op_deg": float(np.degrees(cum_u[:n_op].mean())),
                "u_extra_bg_deg": float(np.degrees(cum_u[n_op:].mean())),
                "radius_spread_km": float(np.ptp(np.linalg.norm(st[:, :3], axis=1))) / 1e3,
                **analytic_screen(raan, u, inc_now, n_op, radius, threshold),
            }
        )
        sim.reset_conjunctions()
        print(
            f"{rule} {model} hour {step * bin_hours:g}: inter pairs {rows[-1]['inter_pairs']}, "
            f"intra pairs {rows[-1]['intra_pairs']}, {rows[-1]['seconds']:.0f}s",
            flush=True,
        )

    fields = list(rows[-1])
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--rule", required=True)
    p.add_argument("--altitude-km", type=float, default=550.0)
    p.add_argument("--days", type=float, default=30)
    p.add_argument("--bin-hours", type=float, default=24.0, help="length of each counting bin")
    p.add_argument("--model", choices=["j2", "full"], default="j2")
    p.add_argument("--threshold-m", type=float, default=5000.0)
    p.add_argument("--ct", type=float, default=135.0)
    p.add_argument(
        "--init",
        choices=["mean", "osculating"],
        default="mean",
        help="mean: equal mean semi-major axis (default); osculating: equal starting radius",
    )
    a = p.parse_args()
    rules = ["walker", "random", "kronecker", "halton", "greedy_maximin"] if a.rule == "all" else [a.rule]
    for rule in rules:
        run(rule, R_EARTH + 1e3 * a.altitude_km, a.days, a.model, a.threshold_m, a.ct, a.init, a.bin_hours)


if __name__ == "__main__":
    main()
