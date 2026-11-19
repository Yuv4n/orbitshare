"""Experiment A: separation statistics as the operator fills the shell.

Analytic only (slotscreen). For each rule and seed, insert up to n_max
satellites beside the background and record, every `record_every` insertions:
    n, min separation (m), pairs under threshold (intra, inter).

Output: results/exp_a.csv
Run:    python experiments/exp_a_growth.py
"""

from __future__ import annotations

import csv
from pathlib import Path

import jax
import jax.numpy as jnp

from slotscreen import rules, scenario, screen
from slotscreen.separation import miss_distance

jax.config.update("jax_enable_x64", True)
OUT = Path(__file__).resolve().parents[1] / "results" / "exp_a.csv"


def background(s: scenario.Scenario) -> rules.Population:
    bg = s.background
    raan, m0 = rules.walker(bg.total, bg.planes, bg.phasing)
    return rules.Population(raan, m0, jnp.full((bg.total,), bg.inclination))


def deploy(rule: str, seed: int, s: scenario.Scenario, bg: rules.Population) -> tuple[jax.Array, jax.Array]:
    n, key = s.operator.n_max, jax.random.PRNGKey(seed)
    if rule == "random":
        return rules.random_uniform(key, n)
    if rule == "walker":
        return rules.walker(n, s.walker_planes, s.walker_phasing)
    if rule == "kronecker":
        shift = tuple(float(x) for x in jax.random.uniform(key, (2,)))
        return rules.kronecker(n, shift=shift)  # type: ignore[arg-type]
    if rule == "halton":
        return rules.halton(n)
    if rule == "greedy_maximin":
        return rules.greedy_maximin(key, n, s.operator.inclination, bg, s.pool_size)
    raise ValueError(rule)


def metrics(k: int, raan: jax.Array, m0: jax.Array, s: scenario.Scenario, bg: rules.Population) -> dict[str, float]:
    """Metrics for the first k operator satellites plus the full background."""
    inc_op = jnp.full((k,), s.operator.inclination)
    all_raan = jnp.concatenate([raan[:k], bg.raan])
    all_m0 = jnp.concatenate([m0[:k], bg.m0])
    all_inc = jnp.concatenate([inc_op, bg.inc])
    mat = screen.pairwise_alpha(all_raan, all_m0, all_inc)
    thr = s.threshold_angle
    intra = screen.count_below(mat[:k, :k], thr)
    inter = jnp.sum(mat[:k, k:] < thr)
    return {
        "n": k,
        "min_sep_m": float(miss_distance(jnp.min(mat[:k, :]), s.radius)),
        "intra_below": int(intra),
        "inter_below": int(inter),
    }


def main() -> None:
    s = scenario.load()
    bg = background(s)
    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["rule", "seed", "n", "min_sep_m", "intra_below", "inter_below"])
        writer.writeheader()
        for rule in s.rule_names:
            seeds = s.seeds if rule in {"random", "kronecker", "greedy_maximin"} else (0,)
            for seed in seeds:
                raan, m0 = deploy(rule, seed, s, bg)
                for k in range(s.operator.record_every, s.operator.n_max + 1, s.operator.record_every):
                    writer.writerow({"rule": rule, "seed": seed, **metrics(k, raan, m0, s, bg)})
                print(f"done {rule} seed={seed}")


if __name__ == "__main__":
    main()
