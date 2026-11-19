"""Float32 behaviour at small separations.

The asin test is a requirement. The acos test records the hypothesis from the
guide; if it fails (acos turns out accurate in float32), drop the claim from the
note and the CV rather than editing the test to pass.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from slotscreen.constants import R_EARTH
from slotscreen.separation import alpha_min_acos, alpha_min_asin

RADIUS = R_EARTH + 550e3
# same plane, phase gaps from 100 m to 10 km
GAPS_M = np.geomspace(100.0, 10_000.0, 25)


def _f32(x: float) -> jnp.ndarray:
    return jnp.asarray(x, dtype=jnp.float32)


@pytest.mark.parametrize("gap", GAPS_M)
def test_asin_float32_accurate(gap: float) -> None:
    d_m0 = gap / RADIUS
    inc = 0.925
    got = alpha_min_asin(_f32(0.0), _f32(d_m0), _f32(inc), _f32(inc))
    assert got.dtype == jnp.float32
    assert abs(float(got) * RADIUS - gap) < 1.0  # metres


@pytest.mark.parametrize("gap", GAPS_M)
def test_acos_float32_degrades(gap: float) -> None:
    d_m0 = gap / RADIUS
    inc = 0.925
    got = alpha_min_acos(_f32(0.0), _f32(d_m0), _f32(inc), _f32(inc))
    err_m = abs(float(got) * RADIUS - gap)
    if gap < 1_000.0:
        assert err_m > 0.5 * gap, f"acos accurate to {err_m:.1f} m at {gap:.0f} m: hypothesis fails"
