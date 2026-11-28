import math

import jax
import jax.numpy as jnp
import pytest

from orbitshare import rules, screen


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


def _bruteforce_greedy(cr, cm, inc, bg: rules.Population, n: int):  # type: ignore[no-untyped-def]
    """Reference greedy on a fixed pool: rescore every candidate against everything, every step."""
    import numpy as np

    from orbitshare.separation import alpha_min_asin_np

    pr, pm, pi = list(np.asarray(bg.raan)), list(np.asarray(bg.m0)), list(np.asarray(bg.inc))
    used: set[int] = set()
    out = []
    for _ in range(n):
        a = alpha_min_asin_np(
            np.asarray(cr)[:, None] - np.array(pr)[None, :],
            np.asarray(cm)[:, None] - np.array(pm)[None, :],
            inc,
            np.array(pi)[None, :],
        )
        score = a.min(axis=1)
        score[list(used)] = -np.inf
        best = int(np.argmax(score))
        used.add(best)
        out.append(best)
        pr.append(float(cr[best]))
        pm.append(float(cm[best]))
        pi.append(inc)
    return out


def test_incremental_greedy_matches_bruteforce(key: jax.Array) -> None:
    """The running-minimum update must choose exactly what full rescoring chooses."""
    inc = 1.22
    bg_raan, bg_m0 = rules.walker(40, 8, 2)
    background = rules.Population(bg_raan, bg_m0, jnp.full((40,), 0.925))
    raan, m0 = rules.greedy_maximin(key, 30, inc, background, pool_size=256)
    cr, cm = rules._pool(key, 256, "kronecker")
    picks = _bruteforce_greedy(cr, cm, inc, background, 30)
    assert bool(jnp.all(raan == cr[jnp.array(picks)])) and bool(jnp.all(m0 == cm[jnp.array(picks)]))


@pytest.mark.parametrize("strategy", ["incremental", "resample"])
def test_both_strategies_beat_random(key: jax.Array, strategy: str) -> None:
    inc = 1.22
    bg_raan, bg_m0 = rules.walker(60, 10, 2)
    background = rules.Population(bg_raan, bg_m0, jnp.full((60,), 0.925))
    g = rules.greedy_maximin(key, 40, inc, background, 256, "kronecker", strategy)
    r = rules.random_uniform(key, 40)

    def score(raan: jax.Array, m0: jax.Array) -> float:
        """Closest approach involving at least one new satellite."""
        incs = jnp.full((40,), inc)
        own = screen.min_separation(raan, m0, incs)
        cross = jnp.min(screen.candidate_scores(raan, m0, incs, background.raan, background.m0, background.inc))
        return float(jnp.minimum(own, cross))

    assert score(*g) > score(*r)


@pytest.mark.parametrize("phasing", range(20))
def test_walker_500_20_collides_exactly_when_phasing_is_odd(phasing: int) -> None:
    """Opposite planes (d_raan = pi) meet only if the phase offset is odd, so each of the
    250 antipodal-plane satellite pairs collides for every odd F and for no even F."""
    raan, m0 = rules.walker(500, 20, phasing)
    alpha = screen.pairwise_alpha(raan, m0, jnp.full(500, 0.925))
    exact = int(screen.count_below(alpha, 1e-6))
    assert exact == (250 if phasing % 2 else 0)
