"""Shared scenario construction for all experiments."""

from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from orbitshare import rules, scenario

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
WALKER_BEST = RESULTS / "walker_best.json"

# Rules whose output depends on the seed
SEEDED = {"random", "kronecker", "greedy_maximin"}


def background(s: scenario.Scenario) -> rules.Population:
    bg = s.background
    raan, m0 = rules.walker(bg.total, bg.planes, bg.phasing)
    return rules.Population(raan, m0, jnp.full((bg.total,), bg.inclination))


def walker_params(s: scenario.Scenario) -> tuple[int, int]:
    """Operator Walker (planes, phasing): the searched optimum if available, else the config."""
    if WALKER_BEST.exists():
        best = json.loads(WALKER_BEST.read_text())
        return int(best["planes"]), int(best["phasing"])
    return s.walker_planes, s.walker_phasing


def deploy(
    rule: str,
    seed: int,
    s: scenario.Scenario,
    bg: rules.Population,
    n: int | None = None,
    pool_size: int | None = None,
    pool: str = "kronecker",
) -> tuple[jax.Array, jax.Array]:
    n = s.operator.n_max if n is None else n
    key = jax.random.PRNGKey(seed)
    if rule == "random":
        return rules.random_uniform(key, n)
    if rule == "walker":
        planes, phasing = walker_params(s)
        return rules.walker(n, planes, phasing)
    if rule == "kronecker":
        shift = tuple(float(x) for x in np.asarray(jax.random.uniform(key, (2,))))
        return rules.kronecker(n, shift=(shift[0], shift[1]))
    if rule == "halton":
        return rules.halton(n)
    if rule == "greedy_maximin":
        k = s.pool_size if pool_size is None else pool_size
        return rules.greedy_maximin(key, n, s.operator.inclination, bg, k, pool)
    raise ValueError(rule)


def save_configuration(path: Path, raan: jax.Array, m0: jax.Array, s: scenario.Scenario, bg: rules.Population) -> None:
    """Operator rows first, then background: exp_b_drift relies on this order."""
    np.savez(
        path,
        raan=np.concatenate([np.asarray(raan), np.asarray(bg.raan)]),
        m0=np.concatenate([np.asarray(m0), np.asarray(bg.m0)]),
        inc=np.concatenate([np.full(len(raan), s.operator.inclination), np.asarray(bg.inc)]),
        n_operator=len(raan),
    )
