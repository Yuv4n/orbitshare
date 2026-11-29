"""Headline figure: close approaches to an existing operator as a new one fills the shell.

Places 1,000 satellites at 70 degrees beside a 500-satellite Walker background at 53 degrees,
once at random and once by greedy maximin, and counts pairs with the background closer than
5 km at placement (closed form, no propagation). One seed per rule; the ten-seed medians are
in README.md.

Run from the repository root: python examples/insertion_figure.py
Output: docs/orbitshare_insertion.png
"""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

jax.config.update("jax_enable_x64", True)

from orbitshare import rules, scenario  # noqa: E402
from orbitshare.separation import alpha_min_asin, miss_distance  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "docs" / "orbitshare_insertion.png"
STEP = 10


def cross_pairs_below(
    raan: jax.Array, m0: jax.Array, s: scenario.Scenario, bg: rules.Population
) -> tuple[np.ndarray, np.ndarray]:
    """Cumulative count of (operator, background) pairs under the threshold after each STEP insertions."""
    alpha = alpha_min_asin(
        raan[:, None] - bg.raan[None, :], m0[:, None] - bg.m0[None, :], s.operator.inclination, bg.inc[None, :]
    )
    close = np.asarray(miss_distance(alpha, s.radius) < s.threshold).sum(axis=1)
    n = np.arange(STEP, raan.shape[0] + 1, STEP)
    return n, np.cumsum(close)[n - 1]


def main() -> None:
    s = scenario.load()
    b = s.background
    raan_bg, m0_bg = rules.walker(b.total, b.planes, b.phasing)
    bg = rules.Population(raan_bg, m0_bg, jnp.full((b.total,), b.inclination))
    key = jax.random.PRNGKey(0)
    placed = {
        "Random": rules.random_uniform(key, s.operator.n_max),
        "Greedy maximin": rules.greedy_maximin(key, s.operator.n_max, s.operator.inclination, bg, s.pool_size),
    }

    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=200)
    for (label, (raan, m0)), colour in zip(placed.items(), ("#f47230", "#257de0"), strict=True):
        n, count = cross_pairs_below(raan, m0, s, bg)
        ax.plot(n, count, color=colour, lw=2.4, label=f"{label} ({count[-1]} pairs)")
    ax.set_xlabel("Satellites placed by the new operator")
    ax.set_ylabel("Pairs with the other operator\nunder 5 km at placement")
    ax.set_title("Greedy insertion avoids the other operator's satellites", loc="left", fontsize=11)
    ax.legend(frameon=False, loc="upper left")
    ax.grid(color="#e4e4e4", lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    OUT.parent.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT)


if __name__ == "__main__":
    main()
