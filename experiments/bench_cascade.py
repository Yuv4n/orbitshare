"""All-pairs closed-form screening against one propagated orbit in cascade.

Both are timed on the same 1,500-satellite configuration (1,000 new satellites
from the greedy rule plus the 500-satellite background):

    closed form: every distinct pair, 1,124,250 minimum separations, once;
    cascade:     the whole population propagated for one orbital period (5,739 s)
                 under J2 with conjunction detection at the threshold.

The two answer different questions (see the README): the closed form scores
pairs over all time in one evaluation, cascade reports the conjunctions that
actually occur along one orbit. Median of repeated runs; JIT compile excluded.

Input:  results/config_greedy_maximin.npz
Output: results/bench_cascade.csv
"""

from __future__ import annotations

import csv
import math
import platform
import statistics
import time

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from exp_b_drift import MU, R_EARTH, load_configuration, mean_element_states  # noqa: E402

from orbitshare import screen  # noqa: E402
from orbitshare.separation import alpha_min_asin_np  # noqa: E402

RESULTS_CSV = "bench_cascade.csv"
REPEATS = 15
CASCADE_REPEATS = 5


def median_time(fn, repeats: int) -> float:  # type: ignore[no-untyped-def]
    runs = []
    for _ in range(repeats):
        t = time.perf_counter()
        fn()
        runs.append(time.perf_counter() - t)
    return statistics.median(runs)


def main() -> None:
    import cascade as csc

    from common import RESULTS

    radius = R_EARTH + 550e3
    raan, u, inc, n_op = load_configuration("greedy_maximin")
    n = len(raan)
    pairs = n * (n - 1) // 2
    rows = []

    r64, m64, i64 = (jnp.asarray(x, dtype=jnp.float64) for x in (raan, u, inc))
    r32, m32, i32 = (jnp.asarray(x, dtype=jnp.float32) for x in (raan, u, inc))
    screen.pairwise_alpha(r64, m64, i64).block_until_ready()
    screen.pairwise_alpha(r32, m32, i32).block_until_ready()
    rows.append(
        (
            "closed_form_numpy_f64",
            median_time(
                lambda: alpha_min_asin_np(
                    raan[:, None] - raan[None, :], u[:, None] - u[None, :], inc[:, None], inc[None, :]
                ),
                REPEATS,
            ),
        )
    )
    for name, args in (("closed_form_jax_f64", (r64, m64, i64)), ("closed_form_jax_f32", (r32, m32, i32))):
        rows.append((name, median_time(lambda a=args: screen.pairwise_alpha(*a).block_until_ready(), REPEATS)))

    dyn = csc.dynamics.simple_earth(J2=True, J3=False, J4=False, C22S22=False, drag=False)
    state = mean_element_states(radius, raan, u + 1e-9, inc, dyn, 135.0)
    period = 2 * math.pi * math.sqrt(radius**3 / MU)

    def one_orbit(conj: bool):  # type: ignore[no-untyped-def]
        def run() -> None:
            kw = {"conj_thresh": 5000.0, "min_coll_radius": float("inf")} if conj else {}
            csc.sim(state, 135.0, dyn=dyn, **kw).propagate_until(period)

        return run

    one_orbit(True)()  # warm up cascade's JIT
    rows.append(("cascade_one_orbit_with_conjunctions", median_time(one_orbit(True), CASCADE_REPEATS)))
    rows.append(("cascade_one_orbit_propagation_only", median_time(one_orbit(False), CASCADE_REPEATS)))

    meta = f"{platform.platform()} | {platform.machine()} | jax {jax.__version__} | cascade {csc.__version__}"
    with (RESULTS / RESULTS_CSV).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["# " + meta])
        w.writerow(["satellites", "pairs", "what", "median_s"])
        for what, t in rows:
            w.writerow([n, pairs, what, t])
            print(f"{what:40s} {t:.4f} s")
    print(meta, "| period", period, "s |", n, "satellites,", pairs, "pairs")


if __name__ == "__main__":
    main()
