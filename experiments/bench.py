"""Benchmark table T1: pairs screened per second.

Configurations: NumPy float64, JAX float64, JAX float32. Cascade's propagated
equivalent is timed separately in exp_b and added to the table by hand, with
its own definition of "screened" stated in the README.

Reports the median of repeated runs, excludes JIT compile time and reports it
separately. Records machine and library versions.

Output: results/bench.csv
"""

from __future__ import annotations

import csv
import platform
import statistics
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from slotscreen import screen  # noqa: E402
from slotscreen.separation import alpha_min_asin_np  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results" / "bench.csv"
SIZES = [45, 141, 447, 1414]  # about 1e3, 1e4, 1e5, 1e6 distinct pairs
REPEATS = 15


def population(n: int, dtype: type) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    raan = rng.uniform(0, 2 * np.pi, n).astype(dtype)
    m0 = rng.uniform(0, 2 * np.pi, n).astype(dtype)
    inc = np.where(rng.random(n) < 0.5, 0.925, 1.222).astype(dtype)
    return raan, m0, inc


def time_numpy(n: int) -> float:
    raan, m0, inc = population(n, np.float64)
    runs = []
    for _ in range(REPEATS):
        t = time.perf_counter()
        alpha_min_asin_np(raan[:, None] - raan[None, :], m0[:, None] - m0[None, :], inc[:, None], inc[None, :])
        runs.append(time.perf_counter() - t)
    return statistics.median(runs)


def time_jax(n: int, dtype: type) -> tuple[float, float]:
    raan, m0, inc = (jnp.asarray(x) for x in population(n, dtype))
    f = jax.jit(screen.pairwise_alpha)
    t = time.perf_counter()
    f(raan, m0, inc).block_until_ready()
    compile_s = time.perf_counter() - t
    runs = []
    for _ in range(REPEATS):
        t = time.perf_counter()
        f(raan, m0, inc).block_until_ready()
        runs.append(time.perf_counter() - t)
    return statistics.median(runs), compile_s


def main() -> None:
    OUT.parent.mkdir(exist_ok=True)
    meta = f"{platform.platform()} | {platform.processor()} | jax {jax.__version__} | numpy {np.__version__}"
    print(meta)
    with OUT.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["# " + meta])
        w.writerow(["n", "pairs", "backend", "median_s", "pairs_per_s", "compile_s"])
        for n in SIZES:
            pairs = n * (n - 1) // 2
            t = time_numpy(n)
            w.writerow([n, pairs, "numpy_f64", t, pairs / t, ""])
            for name, dt in (("jax_f64", np.float64), ("jax_f32", np.float32)):
                t, c = time_jax(n, dt)
                w.writerow([n, pairs, name, t, pairs / t, c])
            print(f"n={n} done")


if __name__ == "__main__":
    main()
