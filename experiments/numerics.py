"""Numerical accuracy of the two closed forms in float32 and float64.

For true separations from 10 m to 100 km on the 550 km shell, build pairs that
achieve exactly that separation, evaluate both forms in both precisions, and
record the absolute error in metres against the float64 half-angle form (itself
validated against brute-force propagation in tests/test_oracle.py).

Two geometries: the same plane (phase gap only) and crossing planes (the
operator's 70 deg against the background's 53 deg, with dF set to give the target).

A third, unstructured sweep draws arbitrary angle differences (up to +-pi) for the
same two inclinations: there the float32 error is dominated by rounding the input angles
themselves (half an ulp near pi is 1.2e-7 rad, about 0.8 m on this shell).

Outputs: results/numerics.csv, results/numerics_random.csv
"""

from __future__ import annotations

import csv

import jax.numpy as jnp
import numpy as np

from common import RESULTS
from orbitshare import scenario
from orbitshare.separation import alpha_min_acos, alpha_min_asin

TARGETS_M = np.geomspace(10.0, 100_000.0, 61)


def crossing_pair(alpha: float, i1: float, i2: float, d_raan: float) -> float:
    """d_m0 that gives separation alpha for the given planes (inverts the half-angle form)."""
    k = np.sqrt((1 + np.cos(i1) * np.cos(i2) + np.sin(i1) * np.sin(i2) * np.cos(d_raan)) / 2)
    phi = np.arctan2(-np.sin(d_raan / 2) * np.cos((i1 + i2) / 2), np.cos(d_raan / 2) * np.cos((i1 - i2) / 2))
    d_f = 2 * np.arcsin(np.sin(alpha / 2) / k)
    return float(d_f + 2 * phi)


def random_angle_sweep(radius: float, i1: float, i2: float, n: int = 200_000) -> list[dict[str, float | str]]:
    """Worst float32 errors over arbitrary (d_raan, d_m0) in [-pi, pi], against the float64 half-angle form."""
    rng = np.random.default_rng(0)
    d_raan, d_m0 = rng.uniform(-np.pi, np.pi, (2, n))
    ref = 2 * radius * np.sin(np.asarray(alpha_min_asin(d_raan, d_m0, i1, i2)) / 2)
    rows: list[dict[str, float | str]] = []
    for form, fn in (("asin", alpha_min_asin), ("acos", alpha_min_acos)):
        got32 = fn(jnp.asarray(d_raan, jnp.float32), jnp.asarray(d_m0, jnp.float32), jnp.float32(i1), jnp.float32(i2))
        err = np.abs(2 * radius * np.sin(np.asarray(got32, dtype=np.float64) / 2) - ref)
        rows.append(
            {
                "form": form,
                "dtype": "float32",
                "samples": n,
                "max_abs_error_m": float(err.max()),
                "p99.9_abs_error_m": float(np.quantile(err, 0.999)),
            }
        )
    return rows


def main() -> None:
    s = scenario.load()
    radius = s.radius
    i_op, i_bg = s.operator.inclination, s.background.inclination
    rows = []
    for target in TARGETS_M:
        alpha = 2 * np.arcsin(target / (2 * radius))
        cases = {
            "same_plane": (0.0, alpha, i_op, i_op),
            "crossing": (0.7, crossing_pair(alpha, i_op, i_bg, 0.7), i_op, i_bg),
        }
        for geometry, (d_o, d_m, i1, i2) in cases.items():
            ref = float(alpha_min_asin(jnp.float64(d_o), jnp.float64(d_m), jnp.float64(i1), jnp.float64(i2)))
            ref_m = 2 * radius * np.sin(ref / 2)
            for form, fn in (("asin", alpha_min_asin), ("acos", alpha_min_acos)):
                for dtype in (jnp.float32, jnp.float64):
                    got = float(fn(dtype(d_o), dtype(d_m), dtype(i1), dtype(i2)))
                    got_m = 2 * radius * np.sin(got / 2)
                    rows.append(
                        {
                            "geometry": geometry,
                            "form": form,
                            "dtype": np.dtype(dtype).name,
                            "true_m": ref_m,
                            "computed_m": got_m,
                            "abs_error_m": abs(got_m - ref_m),
                        }
                    )
    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / "numerics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    sweep = random_angle_sweep(radius, i_op, i_bg)
    with (RESULTS / "numerics_random.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sweep[0]))
        w.writeheader()
        w.writerows(sweep)
    for row in sweep:
        print(f"random angles {row['form']} float32: max error {row['max_abs_error_m']:.3g} m")
    for geometry in ("same_plane", "crossing"):
        for form in ("asin", "acos"):
            for dt in ("float32", "float64"):
                errs = [
                    r["abs_error_m"]
                    for r in rows
                    if r["geometry"] == geometry and r["form"] == form and r["dtype"] == dt
                ]
                print(f"{geometry:10s} {form} {dt}: max error {max(errs):.3g} m")


if __name__ == "__main__":
    main()
