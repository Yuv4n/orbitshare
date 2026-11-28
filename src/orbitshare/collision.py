"""Collision-probability indicators for conjunctions between circular orbits.

A conjunction is an encounter: two objects pass each other at relative speed
v_rel, and over the short time that takes, their relative position is a straight
line. Seen in the encounter plane (perpendicular to the relative velocity) the
miss vector m is a point, and the position uncertainty of the pair is a bivariate
Gaussian with covariance C. The probability of collision is the probability mass
of that Gaussian inside a disc of radius `hbr` (the combined hard-body radius)
centred on the origin (Foster 1992; Chan 2008):

    Pc = integral over |x| < hbr of N(x; m, C) dx.

All lengths are in metres. The covariance enters through its two principal
standard deviations (sigma_x, sigma_z); the miss vector through its components
(m_x, m_z) along those axes. Nothing here knows an object's real covariance: the
experiments take one assumed, isotropic value and say so.

For an equal-radius circular pair the closest approach of the closed form is
`separation.alpha_min_asin`; `separation.miss_distance` turns it into the miss
distance m, and the functions below turn m into a probability.

Two indicators are built on `Pc`:

* a *persistent* pair (both satellites in one constellation drift together, so the
  same miss distance repeats at every encounter): expected collisions =
  encounters x Pc(m);
* a *sweeping* pair (the relative phase drifts through every value, as for two
  inclinations): the phase-averaged Pc per encounter, `phase_averaged_pc`.

Everything here is elementwise JAX and broadcasts over arrays.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import ArrayLike

from orbitshare.constants import MU_EARTH

Array = jax.Array


def pc_small_hbr(m_x: ArrayLike, m_z: ArrayLike, sigma_x: ArrayLike, sigma_z: ArrayLike, hbr: ArrayLike) -> Array:
    """Probability of collision, small-disc approximation.

        Pc ~ hbr^2 / (2 sigma_x sigma_z) * exp(-(m_x^2/sigma_x^2 + m_z^2/sigma_z^2) / 2)

    This is the disc area times the Gaussian density at the disc centre. It is
    accurate when the density is nearly constant across the disc, roughly when
    hbr is under a third of the smaller sigma (see `pc_disc` for the general
    case and tests/test_collision.py for the measured error).
    """
    m_x, m_z, sx, sz, r = (jnp.asarray(v) for v in (m_x, m_z, sigma_x, sigma_z, hbr))
    expo = -0.5 * ((m_x / sx) ** 2 + (m_z / sz) ** 2)
    return r**2 / (2.0 * sx * sz) * jnp.exp(expo)


def pc_isotropic(miss: ArrayLike, sigma: ArrayLike, hbr: ArrayLike) -> Array:
    """`pc_small_hbr` with equal standard deviations in both axes.

    `miss` (miss distance), `sigma` (1-sigma position uncertainty) and `hbr` (combined hard-body radius)
    in metres. Valid when `hbr` is under about a third of `sigma`; returns a probability in [0, 1].
    """
    return pc_small_hbr(miss, 0.0, sigma, sigma, hbr)


def pc_disc(
    m_x: ArrayLike,
    m_z: ArrayLike,
    sigma_x: ArrayLike,
    sigma_z: ArrayLike,
    hbr: ArrayLike,
    n_radial: int = 32,
    n_angular: int = 64,
) -> Array:
    """Probability of collision by quadrature over the disc (no small-disc assumption).

    Gauss-Legendre in the radius, a periodic trapezoid rule in the angle. It
    converges geometrically while the Gaussian is smooth over the disc, i.e. while
    hbr is not much larger than the smaller sigma; the default order is accurate to
    better than 1e-9 relative for hbr <= 2 sigma.
    """
    m_x, m_z, sx, sz, r = (jnp.asarray(v, dtype=float) for v in (m_x, m_z, sigma_x, sigma_z, hbr))
    nodes, weights = np.polynomial.legendre.leggauss(n_radial)
    rho = 0.5 * (nodes + 1.0)  # in (0, 1)
    w_rho = 0.5 * weights
    theta = 2.0 * math.pi * (np.arange(n_angular) + 0.5) / n_angular
    # Shapes: (..., n_radial, n_angular) after broadcasting the scalars against the grid.
    shape = jnp.broadcast_shapes(m_x.shape, m_z.shape, sx.shape, sz.shape, r.shape)

    def big(a: Array) -> Array:
        return jnp.broadcast_to(a, shape)[..., None, None]

    rr = big(r) * jnp.asarray(rho)[:, None]
    x = rr * jnp.cos(jnp.asarray(theta))[None, :]
    z = rr * jnp.sin(jnp.asarray(theta))[None, :]
    expo = -0.5 * (((x - big(m_x)) / big(sx)) ** 2 + ((z - big(m_z)) / big(sz)) ** 2)
    pdf = jnp.exp(expo) / (2.0 * math.pi * big(sx) * big(sz))
    integrand = pdf * rr  # the polar Jacobian
    inner = jnp.sum(integrand, axis=-1) * (2.0 * math.pi / n_angular)  # integral over angle
    return jnp.sum(inner * jnp.asarray(w_rho) * big(r)[..., 0], axis=-1)  # d rr = hbr d rho


def miss_for_pc(pc: ArrayLike, sigma: ArrayLike, hbr: ArrayLike) -> Array:
    """Miss distance (m) at which the isotropic small-disc Pc equals `pc`.

    Inverts `pc_isotropic`:  m = sigma sqrt(2 ln(hbr^2 / (2 sigma^2 pc))). NaN when
    `pc` exceeds the peak value hbr^2 / (2 sigma^2), which no miss distance reaches.
    """
    pc, sigma, hbr = (jnp.asarray(v) for v in (pc, sigma, hbr))
    arg = hbr**2 / (2.0 * sigma**2 * pc)
    return jnp.where(arg >= 1.0, sigma * jnp.sqrt(2.0 * jnp.log(jnp.maximum(arg, 1.0))), jnp.nan)


def effective_sigma(sigma: ArrayLike, model_sigma: ArrayLike) -> Array:
    """Position uncertainty widened by the error of the model that produced the miss distance.

    The closed form describes mean elements. Its miss distance differs from the true one by a
    displacement (J2 short-period terms, several km at 550 km) that is unknown to the model and
    roughly independent from pair to pair. Averaging the Pc over a Gaussian model error of
    standard deviation `model_sigma` convolves two Gaussians, so it is the Pc with

        sigma_eff = sqrt(sigma^2 + model_sigma^2).

    Use it for pairs whose geometry is not shared (different inclinations); for two satellites that
    move together the displacement is shared and cancels, and plain `sigma` is the better choice.
    """
    return jnp.hypot(jnp.asarray(sigma), jnp.asarray(model_sigma))


def orbital_period(radius: float) -> float:
    """Period (s) of a circular Keplerian orbit of `radius` (m), two-body motion."""
    return float(2.0 * math.pi * math.sqrt(radius**3 / MU_EARTH))


def encounters(radius: float, duration: float) -> float:
    """Number of closest-approach events per pair in `duration` seconds.

    Two circular orbits of equal radius meet twice per revolution: cos(theta) has
    period pi in the orbital phase (see `separation`), so the closest approach
    recurs every half period.
    """
    return 2.0 * duration / orbital_period(radius)


def phase_averaged_pc(k: ArrayLike, sigma: ArrayLike, hbr: ArrayLike, radius: float) -> Array:
    """Pc per encounter for a *sweeping* pair, averaged over its relative phase.

    When the relative phase dF of a pair drifts through every value (two different
    inclinations), its encounter miss distance is d = R alpha with
    alpha = 2 asin(k |sin(dF / 2)|) (`separation.alpha_min_asin`), small only near
    dF = 0 (mod 2 pi). Averaging the isotropic small-disc Pc over dF uniform in
    [0, 2 pi) and using alpha ~ k |dF| near zero gives

        <Pc> = hbr^2 / (2 sqrt(2 pi) sigma R k),

    capped at the peak value hbr^2 / (2 sigma^2) (which holds when k is so small
    that every encounter is nearly head-on, k <~ sigma / R). Here k is the factor of
    the half-angle form, k = sqrt((1 + cos gamma) / 2) with gamma the angle between
    the orbit normals; it is 1 for coplanar orbits and 0 for head-on ones.

    The average is the right expected value when encounters sample the relative
    phase evenly, which a drifting pair does over a full relative cycle (about 49
    days for 53 and 70 degrees at 550 km); over shorter spans it is the expected
    value over the unknown starting phase.
    """
    k, sigma, hbr = (jnp.asarray(v) for v in (k, sigma, hbr))
    mean = hbr**2 / (2.0 * math.sqrt(2.0 * math.pi) * sigma * radius * k)
    peak = hbr**2 / (2.0 * sigma**2)
    return jnp.minimum(mean, peak)


def pair_k(d_raan: ArrayLike, i1: ArrayLike, i2: ArrayLike) -> Array:
    """The factor k of the half-angle form for a pair at given node and inclination difference.

    k^2 = cos^2((i1 - i2) / 2) cos^2(d_raan / 2) + cos^2((i1 + i2) / 2) sin^2(d_raan / 2),
    the sum-of-squares form used by `separation.alpha_min_asin`.
    """
    d_raan, i1, i2 = (jnp.asarray(v) for v in (d_raan, i1, i2))
    half = d_raan / 2.0
    x = jnp.cos(half) * jnp.cos((i1 - i2) / 2.0)
    y = jnp.sin(half) * jnp.cos((i1 + i2) / 2.0)
    return jnp.minimum(jnp.hypot(x, y), 1.0)
