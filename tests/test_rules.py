import math

import jax
import jax.numpy as jnp
import pytest

from slotscreen import rules, screen


def _in_torus(raan: jax.Array, m0: jax.Array) -> bool:
    return bool(jnp.all((raan >= 0) & (raan < 2 * math.pi) & (m0 >= 0) & (m0 < 2 * math.pi)))


@pytest.mark.parametrize(
    "make",
    [
        lambda: rules.walker(40, 8, 1),
        lambda: rules.kronecker(40),
        lambda: rules.halton(40),
        lambda: rules.random_uniform(jax.random.PRNGKey(1), 40),
    ],
)
def test_shape_and_range(make) -> None:  # type: ignore[no-untyped-def]
    raan, m0 = make()
    assert raan.shape == m0.shape == (40,)
    assert _in_torus(raan, m0)


def test_walker_planes() -> None:
    raan, _ = rules.walker(40, 8, 1)
    assert len(set(round(float(r), 9) for r in raan)) == 8


def test_walker_prefix_spans_planes() -> None:
    """Bit-reversed order: the first P satellites sit in P distinct planes."""
    raan, _ = rules.walker(40, 8, 1)
    assert len(set(round(float(r), 9) for r in raan[:8])) == 8


def test_deterministic() -> None:
    assert bool(jnp.all(rules.kronecker(10)[0] == rules.kronecker(10)[0]))


def test_greedy_beats_random(key: jax.Array) -> None:
    inc = 1.22
    bg_raan, bg_m0 = rules.walker(60, 10, 1)
    background = rules.Population(bg_raan, bg_m0, jnp.full((60,), 0.925))
    g_raan, g_m0 = rules.greedy_maximin(key, 60, inc, background, pool_size=512)
    r_raan, r_m0 = rules.random_uniform(key, 60)

    def min_sep(raan: jax.Array, m0: jax.Array) -> float:
        return float(
            screen.min_separation(
                jnp.concatenate([raan, background.raan]),
                jnp.concatenate([m0, background.m0]),
                jnp.concatenate([jnp.full((60,), inc), background.inc]),
            )
        )

    assert min_sep(g_raan, g_m0) > min_sep(r_raan, r_m0)
