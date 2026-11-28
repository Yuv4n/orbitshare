"""Derive the screening margin of the time-aware rule from the short-period displacement.

The margin (configs/scenario.toml, `screening_margin_km`) was calibrated in cascade
(calibrate_margin.py). The displacement of `orbitshare.shortperiod` predicts how far a pair of satellites
is from its mean-element separation. For the 1,000 operator and 500 background satellites of the
committed greedy configuration, injected on osculating circles, this samples random pairs and random
times over 30 days and records the length of the relative displacement of the two satellites at a common
position (the quantity the mean-element prediction is off by), and its quantiles.

If the margin is the smallest value that makes the prediction safe for a given fraction of pairs, it should
equal that quantile of the relative displacement. Output: results/margin_derived.csv
Run:    python experiments/derive_margin.py
"""

from __future__ import annotations

import csv

import jax
import jax.numpy as jnp
import numpy as np
from exp_b_drift import RESULTS, load_configuration
from exp_e_corrected import population

from orbitshare import scenario
from orbitshare import shortperiod as sp

jax.config.update("jax_enable_x64", True)


def main() -> None:
    s = scenario.load()
    raan, u, inc, n_op = load_configuration("greedy_maximin")
    op = sp.Mean(*(f.reshape(-1) for f in population(raan[:n_op], u[:n_op], inc[:n_op], s.radius, (n_op, 1))))
    bg_n = len(raan) - n_op
    bg = sp.Mean(*(f.reshape(-1) for f in population(raan[n_op:], u[n_op:], inc[n_op:], s.radius, (bg_n, 1))))
    rng = np.random.default_rng(0)
    n = 200_000
    i, j = rng.integers(0, n_op, n), rng.integers(0, bg_n, n)
    t = rng.uniform(0.0, s.shells.days * 86400.0, n)
    phase = jnp.asarray(rng.uniform(0.0, 2.0 * np.pi, n))  # argument of latitude of the common encounter point
    rows = []
    disp = []
    for mean, idx in ((op, i), (bg, j)):
        m = sp.Mean(*(f[idx] for f in mean))
        moved = sp.advance(m, t)
        moved = moved._replace(u=phase, e_r=moved.e_r, e_t=moved.e_t)
        # eccentricity vector components were advanced to the sampled time at the sampled position's own u, so
        # re-express them at `phase`: keep the inertial in-plane vector and rotate to the new rotating frame.
        ex = m.e_r * jnp.cos(m.u) - m.e_t * jnp.sin(m.u)
        ey = m.e_r * jnp.sin(m.u) + m.e_t * jnp.cos(m.u)
        ang = sp.apsidal_rate(m.a, m.inc) * t
        ex2, ey2 = ex * jnp.cos(ang) - ey * jnp.sin(ang), ex * jnp.sin(ang) + ey * jnp.cos(ang)
        moved = moved._replace(
            e_r=ex2 * jnp.cos(phase) + ey2 * jnp.sin(phase), e_t=-ex2 * jnp.sin(phase) + ey2 * jnp.cos(phase)
        )
        x, y, z = sp.displacement(moved)
        r_hat, t_hat, n_hat = sp.frame(moved.raan, phase, moved.inc)
        disp.append(x[:, None] * r_hat + y[:, None] * t_hat + z[:, None] * n_hat)
    # Displacement at one point: the two satellites meet there with their own orbit frames, so subtract the vectors.
    relative = np.linalg.norm(np.asarray(disp[1] - disp[0]), axis=1)
    single = np.linalg.norm(np.asarray(disp[0]), axis=1)
    for q in (50, 90, 95, 99, 100):
        rows.append(
            {
                "quantile_pct": q,
                "relative_displacement_km": float(np.percentile(relative, q)) / 1e3,
                "single_displacement_km": float(np.percentile(single, q)) / 1e3,
            }
        )
        print(rows[-1])
    with (RESULTS / "margin_derived.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
