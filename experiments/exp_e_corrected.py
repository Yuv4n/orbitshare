"""Experiment E, corrected: collision indicators with the first-order short-period displacement.

`exp_e_collision.py` found that the plain closed form overstates the expected collisions against cascade
and repaired the cross-operator value with one fitted error of 7.4 km. Here the displacement is derived
instead (`orbitshare.shortperiod`): each satellite of a committed configuration is taken to be injected on
an osculating circle (as cascade's mean-element states are), converted to mean elements and a mean
eccentricity vector, and the offset this leaves at each encounter enters the probability of collision
(`orbitshare.exposure.expected_collisions_displaced`, `orbitshare.encounter`).

Per rule, over `--days` days, three variants of the cross-operator expectation and two of the
within-constellation expectation, next to cascade's sum from results/exp_e_collision.csv:
    sigma only                    the plain closed form (mean elements, no displacement);
    sigma + fitted model error    sigma widened by `model_sigma_m`, as in exp_e_collision.py;
    short-period corrected        sigma only, with the displacement at each encounter.
The within-constellation value samples the encounter geometry every `--samples` evenly spaced times, because the
eccentricity vectors rotate at the apsidal rate and the offsets of a pair change with them.

It also tests the explanation offered for the within-constellation overstatement, that the displacement
is shared between satellites at one inclination: for the closest within-constellation pairs, the ratio
of the rms relative displacement of a pair to the rms displacement of one satellite (a ratio of
sqrt(2) = 1.41 means independent displacements, 0 means fully shared), and, for 40 pairs, the corrected
closest approach against cascade's (results/shortperiod_pairs.csv).

Inputs:  results/config_<rule>.npz, results/exp_e_collision.csv
Outputs: results/exp_e_collision_v2.csv, results/exp_e_sigma_v2.csv,
         results/shortperiod_pairs.csv, results/shortperiod_shared.csv
Run:     python experiments/exp_e_corrected.py
"""

from __future__ import annotations

import argparse
import csv

import jax
import jax.numpy as jnp
import numpy as np
from exp_b_drift import RESULTS, load_configuration, mean_element_states

from orbitshare import collision, encounter, exposure, scenario
from orbitshare import shortperiod as sp
from orbitshare.separation import alpha_min_asin, miss_distance

jax.config.update("jax_enable_x64", True)


def population(raan: np.ndarray, u: np.ndarray, inc: np.ndarray, radius: float, shape: tuple[int, int]) -> sp.Mean:
    """Mean elements of satellites injected on osculating circles through (raan, u, inc), with the
    injection radius that makes the mean semi-major axis `radius` (as `mean_element_states` does)."""
    r_ = jnp.asarray(raan).reshape(shape)
    u_ = jnp.asarray(u).reshape(shape)
    i_ = jnp.asarray(inc).reshape(shape)
    r0 = radius + 1.5 * sp.epsilon(radius) * radius * jnp.sin(i_) ** 2 * jnp.cos(2.0 * u_)
    return sp.from_osculating_circular(r_, u_, i_, r0)


def within_expected(mean: sp.Mean, s: scenario.Scenario, sigma: float, hbr: float, days: float, samples: int) -> float:
    """Expected collisions within one population: persistent pairs, with the displacement at their encounters
    sampled at `samples` times over `days`."""
    n = mean.raan.shape[0]
    flat = sp.Mean(*(f.reshape(-1) for f in mean))
    a_cf = alpha_min_asin(
        flat.raan[:, None] - flat.raan[None, :], flat.u[:, None] - flat.u[None, :], flat.inc[:, None], flat.inc[None, :]
    )
    close = np.asarray(miss_distance(a_cf, s.radius) < 60e3) & np.triu(np.ones((n, n), dtype=bool), 1)
    i, j = np.nonzero(close)
    if len(i) == 0:
        return 0.0
    m1 = sp.Mean(*(f[i] for f in flat))
    m2 = sp.Mean(*(f[j] for f in flat))
    total = 0.0
    times = np.linspace(0.0, days * 86400.0, samples)
    for t in times:
        a1, a2 = sp.advance(m1, t), sp.advance(m2, t)
        for branch in (0, 1):
            miss, _ = encounter.true_miss(a1, a2, branch=branch, corrected=True)
            total += float(jnp.sum(collision.pc_isotropic(miss, sigma, hbr)))
    return collision.encounters(s.radius, days * 86400.0) * total / (2 * samples)


def shared_fraction(mean: sp.Mean, s: scenario.Scenario, n_pairs: int = 40) -> dict[str, float]:
    """Rms relative displacement of the closest within-constellation pairs against that of one satellite."""
    flat = sp.Mean(*(f.reshape(-1) for f in mean))
    n = flat.raan.shape[0]
    a_cf = alpha_min_asin(
        flat.raan[:, None] - flat.raan[None, :], flat.u[:, None] - flat.u[None, :], flat.inc[:, None], flat.inc[None, :]
    )
    miss = np.array(miss_distance(a_cf, s.radius))
    miss[np.tril_indices(n)] = np.inf
    order = np.argsort(miss, axis=None)[:n_pairs]
    i, j = np.unravel_index(order, miss.shape)
    out = {}
    for label, (ii, jj) in (
        ("closest", (i, j)),
        ("random", tuple(np.random.default_rng(0).integers(0, n, (2, n_pairs)))),
    ):
        m1 = sp.Mean(*(f[ii] for f in flat))
        m2 = sp.Mean(*(f[jj] for f in flat))
        psi, _ = encounter.mean_encounter(m1, m2)
        d1, d2 = [], []
        for m in (m1, m2):
            moved = sp.advance(m, psi / sp.u_rate(m))
            r, _, _ = sp.frame(moved.raan, moved.u, moved.inc)
            d = sp.position(moved) - moved.a[..., None] * r
            (d1 if m is m1 else d2).append(d)
        one = jnp.concatenate([d1[0], d2[0]])
        out[f"{label}_single_rms_m"] = float(jnp.sqrt(jnp.mean(jnp.sum(one**2, -1))))
        out[f"{label}_relative_rms_m"] = float(jnp.sqrt(jnp.mean(jnp.sum((d2[0] - d1[0]) ** 2, -1))))
        out[f"{label}_ratio"] = out[f"{label}_relative_rms_m"] / out[f"{label}_single_rms_m"]
    return out


def pair_validation(rule: str, s: scenario.Scenario, mean: sp.Mean, closest: int = 40) -> list[dict[str, float]]:
    """For the within-constellation pairs the closed form puts closest, the corrected closest approach (least over
    hourly samples of one day and both encounters) against the smallest distance cascade sees in that day."""
    import cascade as csc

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
    cascade_min: dict[tuple[int, int], float] = {}
    for a, b, d in zip(i[keep].tolist(), j[keep].tolist(), np.asarray(c["dist"])[keep].tolist(), strict=True):
        key = (min(a, b), max(a, b))
        cascade_min[key] = min(d, cascade_min.get(key, float("inf")))
    keys = list(cascade_min)
    ia, ib = np.array([k[0] for k in keys]), np.array([k[1] for k in keys])
    flat = sp.Mean(*(f.reshape(-1) for f in mean))
    m1, m2 = sp.Mean(*(f[ia] for f in flat)), sp.Mean(*(f[ib] for f in flat))
    alpha = alpha_min_asin(m1.raan - m2.raan, m1.u - m2.u, m1.inc, m2.inc)
    closed = np.asarray(miss_distance(alpha, s.radius))
    order = np.argsort(closed)[:closest]
    m1, m2 = sp.Mean(*(f[order] for f in m1)), sp.Mean(*(f[order] for f in m2))
    best = np.full(len(order), np.inf)
    for t in np.arange(0.0, 86400.0, 3600.0):
        a1, a2 = sp.advance(m1, t), sp.advance(m2, t)
        for branch in (0, 1):
            miss, _ = encounter.true_miss(a1, a2, branch=branch, corrected=True)
            best = np.minimum(best, np.asarray(miss))
    return [
        {
            "closed_form_miss_m": float(closed[k]),
            "corrected_miss_m": float(best[n]),
            "cascade_min_distance_m": cascade_min[keys[k]],
        }
        for n, k in enumerate(order)
    ]


def main() -> None:
    s = scenario.load()
    p = argparse.ArgumentParser()
    p.add_argument("--days", type=int, default=30)
    p.add_argument(
        "--rules", nargs="+", default=["random", "walker", "kronecker", "halton", "greedy_maximin", "time_aware_50km"]
    )
    p.add_argument("--samples", type=int, default=240)
    a = p.parse_args()
    sigma, hbr, horizon = s.collision.sigma, s.collision.hbr, a.days * 86400.0
    v1 = {r["rule"]: r for r in csv.DictReader((RESULTS / "exp_e_collision.csv").open())}
    rows = []
    first_means: dict[str, sp.Mean] = {}
    for rule in a.rules:
        raan, u, inc, n_op = load_configuration(rule)
        op = population(raan[:n_op], u[:n_op], inc[:n_op], s.radius, (n_op, 1))
        bg = population(raan[n_op:], u[n_op:], inc[n_op:], s.radius, (1, len(raan) - n_op))
        first_means[rule] = sp.Mean(*(f.reshape(n_op, 1) for f in op))
        d_raan, d_m0 = op.raan - bg.raan, op.u - bg.u
        w_raan = float(
            -1.5
            * sp.mean_motion_array(op.a).reshape(-1)[0]
            * sp.epsilon(op.a).reshape(-1)[0]
            * (jnp.cos(op.inc).reshape(-1)[0] - jnp.cos(bg.inc).reshape(-1)[0])
        )
        w_u = float(sp.u_rate(op).reshape(-1)[0] - sp.u_rate(bg).reshape(-1)[0])
        i_op, i_bg = s.operator.inclination, s.background.inclination
        plain = float(
            exposure.expected_collisions(
                d_raan, d_m0, w_raan, w_u, i_op, i_bg, s.radius, sigma, hbr, 0.0, horizon
            ).sum()
        )
        eff = float(collision.effective_sigma(sigma, s.collision.model_sigma))
        fitted = float(
            exposure.expected_collisions(d_raan, d_m0, w_raan, w_u, i_op, i_bg, s.radius, eff, hbr, 0.0, horizon).sum()
        )
        displaced = float(exposure.expected_collisions_displaced(op, bg, sigma, hbr, 0.0, horizon).sum())
        row = {
            "rule": rule,
            "sigma_m": sigma,
            "hbr_m": hbr,
            "days": a.days,
            "cross_sigma_only": plain,
            "cross_fitted_model_error": fitted,
            "cross_short_period_corrected": displaced,
            "cross_cascade": float(v1[rule]["cascade_inter_expected"]) if rule in v1 else float("nan"),
            "cross_cascade_lo": float(v1[rule]["cascade_inter_lo"]) if rule in v1 else float("nan"),
            "cross_cascade_hi": float(v1[rule]["cascade_inter_hi"]) if rule in v1 else float("nan"),
            "within_sigma_only": float(v1[rule]["analytic_intra_expected"]) if rule in v1 else float("nan"),
            "within_short_period_corrected": within_expected(op, s, sigma, hbr, a.days, a.samples),
            "within_cascade": float(v1[rule]["cascade_intra_expected"]) if rule in v1 else float("nan"),
            "within_cascade_lo": float(v1[rule]["cascade_intra_lo"]) if rule in v1 else float("nan"),
            "within_cascade_hi": float(v1[rule]["cascade_intra_hi"]) if rule in v1 else float("nan"),
        }
        rows.append(row)
        print(row, flush=True)
    with (RESULTS / "exp_e_collision_v2.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    sens = []  # the same comparison at other values of sigma, 30-day cascade intervals from exp_e_sigma.csv
    v1s = list(csv.DictReader((RESULTS / "exp_e_sigma.csv").open()))
    for rule in ("random", "greedy_maximin"):
        if rule not in first_means:
            continue
        raan, u, inc, n_op = load_configuration(rule)
        op = population(raan[:n_op], u[:n_op], inc[:n_op], s.radius, (n_op, 1))
        bg = population(raan[n_op:], u[n_op:], inc[n_op:], s.radius, (1, len(raan) - n_op))
        for sg in (10.0, 100.0, 1000.0):
            ref = next(r for r in v1s if r["rule"] == rule and float(r["sigma_m"]) == sg)
            sens.append(
                {
                    "rule": rule,
                    "sigma_m": sg,
                    "days": a.days,
                    "cross_short_period_corrected": float(
                        exposure.expected_collisions_displaced(op, bg, sg, hbr, 0.0, horizon).sum()
                    ),
                    "cross_cascade": float(ref["cascade_inter_expected"]),
                    "cross_cascade_lo": float(ref["cascade_inter_lo"]),
                    "cross_cascade_hi": float(ref["cascade_inter_hi"]),
                    "within_short_period_corrected": within_expected(op, s, sg, hbr, a.days, a.samples),
                    "within_cascade": float(ref["cascade_intra_expected"]),
                    "within_cascade_lo": float(ref["cascade_intra_lo"]),
                    "within_cascade_hi": float(ref["cascade_intra_hi"]),
                }
            )
            print(sens[-1], flush=True)
    with (RESULTS / "exp_e_sigma_v2.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sens[0]))
        w.writeheader()
        w.writerows(sens)

    shared = [
        {"rule": rule, **shared_fraction(first_means[rule], s)} for rule in ("random", "halton") if rule in first_means
    ]
    with (RESULTS / "shortperiod_shared.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(shared[0]))
        w.writeheader()
        w.writerows(shared)
    print(shared, flush=True)
    pairs = pair_validation("random", s, first_means["random"])
    with (RESULTS / "shortperiod_pairs.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(pairs[0]))
        w.writeheader()
        w.writerows(pairs)


if __name__ == "__main__":
    main()
