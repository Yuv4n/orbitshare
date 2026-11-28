"""Closed-form minimum angular separation between two satellites in circular
orbits of equal radius.

Conventions (all angles in radians):
    d_raan = raan_1 - raan_2
    d_m0   = u0_1 - u0_2        (argument of latitude at epoch; equals the mean
                                 anomaly measured from the node for e = 0)
    i1, i2 = inclinations in [0, pi]

Every function is elementwise and broadcasts over array inputs. Physical miss
distance on a shell of radius R is the chord 2 R sin(alpha / 2).

Derivation (see notes/technical_note.pdf, section 2). With both satellites at
the same angular rate, write r_k(t) = cos t P_k + sin t Q_k, where P_k, Q_k are
the plane basis vectors rotated by each satellite's starting phase. Then

    cos theta(t) = (a + d)/2 + (a - d)/2 cos 2t + (b + c)/2 sin 2t,

with a = P1.P2, b = Q1.P2, c = P1.Q2, d = Q1.Q2, and the closest approach is

    alpha_min = arccos( (a + d)/2 + sqrt((a - d)^2 + (b + c)^2) / 2 ).

References: M. Avendano, D. Arnas, R. Linares, M. Lifson, "Efficient search of
optimal Flower Constellations", Acta Astronautica (2021), arXiv:2003.11970,
which derives the arccos form and restates the Speckman-Lang-Boyce half-angle
form implemented in `alpha_min_asin`.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import ArrayLike, NDArray

Array = jax.Array


def alpha_min_asin(d_raan: ArrayLike, d_m0: ArrayLike, i1: ArrayLike, i2: ArrayLike) -> Array:
    """Speckman-Lang-Boyce half-angle form. The recommended entry point.

        alpha = 2 |asin( k sin(dF / 2) )|
        k     = sqrt((1 + cos i1 cos i2 + sin i1 sin i2 cos d_raan) / 2)
        dF    = d_m0 - 2 phi,
        phi   = atan( -tan(d_raan / 2) cos((i1 + i2) / 2) / cos((i1 - i2) / 2) )

    `phi` is evaluated with atan2 so that d_raan = pi is finite. Where atan2 and
    atan differ (cos(d_raan / 2) < 0) they differ by pi, which shifts dF by 2 pi,
    flips the sign of sin(dF / 2) and is removed by the absolute value.

    k is evaluated as the hypot of the two arguments of that atan2,

        k^2 = cos^2((i1 - i2) / 2) cos^2(d_raan / 2) + cos^2((i1 + i2) / 2) sin^2(d_raan / 2),

    which equals (1 + cos gamma) / 2, gamma being the angle between the orbit
    normals, but is a sum of squares: it does not lose precision as k -> 0, where
    the orbits are nearly the same plane traversed in opposite directions (every
    pass is a head-on collision). The textbook form cancels there and, in float32,
    reported separations of up to 3.4 km for pairs that collide.

    When both atan2 arguments vanish (an equatorial prograde orbit against an
    equatorial retrograde one) phi is arbitrary but k = 0, so the result is 0.

    Accurate in float32 at small separations: sin(alpha / 2) ~ alpha / 2 keeps full
    relative precision, unlike cos(alpha) ~ 1 - alpha^2 / 2.
    """
    d_raan, d_m0, i1, i2 = (jnp.asarray(x) for x in (d_raan, d_m0, i1, i2))
    half = d_raan / 2.0
    y = -jnp.sin(half) * jnp.cos((i1 + i2) / 2.0)
    x = jnp.cos(half) * jnp.cos((i1 - i2) / 2.0)
    phi = jnp.arctan2(y, x)
    k = jnp.minimum(jnp.hypot(x, y), 1.0)
    d_f = d_m0 - 2.0 * phi
    s = jnp.clip(k * jnp.sin(d_f / 2.0), -1.0, 1.0)
    return 2.0 * jnp.abs(jnp.arcsin(s))


def _abcd(d_raan: Array, d_m0: Array, i1: Array, i2: Array) -> tuple[Array, Array, Array, Array]:
    """The four dot products of the arccos form, as published."""
    c_o, s_o, c_m, s_m = jnp.cos(d_raan), jnp.sin(d_raan), jnp.cos(d_m0), jnp.sin(d_m0)
    c1, s1, c2, s2 = jnp.cos(i1), jnp.sin(i1), jnp.cos(i2), jnp.sin(i2)
    a = c_o * c_m - s_o * c1 * s_m
    b = -c_o * s_m - s_o * c1 * c_m
    c = c2 * s_o * c_m + c2 * c_o * c1 * s_m + s2 * s1 * s_m
    d = -c2 * s_o * s_m + c2 * c_o * c1 * c_m + s2 * s1 * c_m
    return a, b, c, d


def alpha_min_acos(d_raan: ArrayLike, d_m0: ArrayLike, i1: ArrayLike, i2: ArrayLike) -> Array:
    """Avendano et al. arccos form.

        alpha = acos( (a + d) / 2 + sqrt((a - d)^2 + (b + c)^2) / 2 )

    Exact in exact arithmetic, but ill-conditioned for small alpha: acos(1 - x)
    ~ sqrt(2x), so a rounding error eps in the argument becomes ~sqrt(2 eps) in
    the angle. In float32 separations of a few kilometres at 550 km altitude
    collapse to 0 (measured: below 1.6 km in the same plane, below 2.9 km for
    crossing planes; results/numerics.csv). Kept for cross-checking and for the
    numerics study.
    """
    d_raan, d_m0, i1, i2 = (jnp.asarray(x) for x in (d_raan, d_m0, i1, i2))
    a, b, c, d = _abcd(d_raan, d_m0, i1, i2)
    x = (a + d) / 2.0 + jnp.sqrt((a - d) ** 2 + (b + c) ** 2) / 2.0
    return jnp.arccos(jnp.clip(x, -1.0, 1.0))


def alpha_min_asin_np(d_raan: ArrayLike, d_m0: ArrayLike, i1: ArrayLike, i2: ArrayLike) -> NDArray[np.floating]:
    """NumPy twin of `alpha_min_asin`, line for line (angles in rad, result in rad). The benchmark baseline."""
    d_raan, d_m0, i1, i2 = (np.asarray(x) for x in (d_raan, d_m0, i1, i2))
    half = d_raan / 2.0
    y = -np.sin(half) * np.cos((i1 + i2) / 2.0)
    x = np.cos(half) * np.cos((i1 - i2) / 2.0)
    phi = np.arctan2(y, x)
    k = np.minimum(np.hypot(x, y), 1.0)
    d_f = d_m0 - 2.0 * phi
    s = np.clip(k * np.sin(d_f / 2.0), -1.0, 1.0)
    out: NDArray[np.floating] = 2.0 * np.abs(np.arcsin(s))
    return out


def miss_distance(alpha: ArrayLike, radius: float) -> Array:
    """Chord length (m) for an angular separation `alpha` (rad) on a shell of `radius` (m): 2 R sin(alpha / 2)."""
    return 2.0 * radius * jnp.sin(jnp.asarray(alpha) / 2.0)
