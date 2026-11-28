import jax
import jax.numpy as jnp
import numpy as np

from orbitshare.screen import candidate_scores, count_below, pairwise_alpha
from orbitshare.separation import alpha_min_asin


def _population(key: jax.Array, n: int, inc: float) -> tuple[jax.Array, jax.Array, jax.Array]:
    k1, k2 = jax.random.split(key)
    raan = jax.random.uniform(k1, (n,), maxval=2 * jnp.pi)
    m0 = jax.random.uniform(k2, (n,), maxval=2 * jnp.pi)
    return raan, m0, jnp.full((n,), inc)


def test_pairwise_matches_scalar(key: jax.Array) -> None:
    raan, m0, inc = _population(key, 12, 0.9)
    mat = pairwise_alpha(raan, m0, inc)
    assert mat.shape == (12, 12)
    assert bool(jnp.all(jnp.isinf(jnp.diag(mat))))
    ref = alpha_min_asin(raan[3] - raan[7], m0[3] - m0[7], inc[3], inc[7])
    np.testing.assert_allclose(mat[3, 7], ref, atol=1e-12)


def test_pairwise_symmetric(key: jax.Array) -> None:
    mat = pairwise_alpha(*_population(key, 20, 1.1))
    finite = jnp.where(jnp.isinf(mat), 0.0, mat)
    np.testing.assert_allclose(finite, finite.T, atol=1e-12)


def test_translation_invariance(key: jax.Array) -> None:
    raan, m0, inc = _population(key, 15, 0.8)
    a = pairwise_alpha(raan, m0, inc)
    b = pairwise_alpha(raan + 1.234, m0 + 0.567, inc)
    np.testing.assert_allclose(jnp.where(jnp.isinf(a), 0, a), jnp.where(jnp.isinf(b), 0, b), atol=1e-10)


def test_count_below_counts_each_pair_once() -> None:
    mat = jnp.array([[jnp.inf, 0.1, 0.5], [0.1, jnp.inf, 0.05], [0.5, 0.05, jnp.inf]])
    assert int(count_below(mat, 0.2)) == 2


def test_candidate_scores_agree_with_pairwise(key: jax.Array) -> None:
    k1, k2 = jax.random.split(key)
    pr, pm, pi = _population(k1, 30, 0.9)
    cr, cm, ci = _population(k2, 8, 1.2)
    scores = candidate_scores(cr, cm, ci, pr, pm, pi)
    full = pairwise_alpha(jnp.concatenate([cr, pr]), jnp.concatenate([cm, pm]), jnp.concatenate([ci, pi]))
    np.testing.assert_allclose(scores, jnp.min(full[:8, 8:], axis=1), atol=1e-12)


def test_candidate_scores_empty_population(key: jax.Array) -> None:
    cr, cm, ci = _population(key, 4, 1.0)
    empty = jnp.zeros((0,))
    assert bool(jnp.all(jnp.isinf(candidate_scores(cr, cm, ci, empty, empty, empty))))
