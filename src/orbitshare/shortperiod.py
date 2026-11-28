"""First-order J2 short-period displacement of a near-circular orbit, and the mean-to-osculating map.

The closed form of `separation` describes circular orbits in mean elements. A real satellite under
J2 is displaced from that orbit by terms of order epsilon = J2 (R / a)^2 (about 9e-4 at 550 km, so a few
kilometres) and, if it was injected on an osculating circle, carries a mean eccentricity of the same
order. This module gives both, to first order in epsilon, and the position they imply.

Derivation (notes/technical_note.pdf, section on short-period terms). Let (R, T, N) be the radial,
along-track and orbit-normal axes of the reference (mean) circular orbit of radius a, mean motion
n = sqrt(mu / a^3), inclination i and argument of latitude u, and write s = sin i, c = cos i.

1. The J2 acceleration on the reference orbit, from the potential
   V = mu J2 R^2 (3 z^2 / r^2 - 1) / (2 r^3), is, with F = n^2 a epsilon,
       a_R = (3 F / 2) (3 s^2 sin^2 u - 1),   a_T = -(3 F / 2) s^2 sin 2u,   a_N = -3 F s c sin u.
2. The displacement (x, y, z) along (R, T, N) from the reference orbit obeys the linearised
   (Clohessy-Wiltshire) equations in the frame rotating at n,
       x'' - 2 n y' - 3 n^2 x = a_R,   y'' + 2 n x' = a_T,   z'' + n^2 z = a_N.
   The linearisation error is of order (displacement / a) times the displacement, tens of metres.
3. The part of a_N at the natural frequency n drives the nodal regression, a secular term of `drift`.
   The constant part of a_R, A_0 = (3 F / 2)(3 s^2 / 2 - 1), shifts the mean radius and the mean
   angular rate. Requiring the mean angular rate to be the secular rate of `drift`,
   theta' - n = (3/2) n epsilon (3 c^2 - 1), in the force balance r theta'^2 = mu / r^2 - A_0 puts the mean
   radius at a + rho with rho = (3/4) epsilon a (1 - 3 c^2). What remains of a_R and a_T has frequency 2n.
   Its periodic solution, x = X cos 2u, y = Y sin 2u, satisfies
       -7 X - 4 Y = -(9/4) F s^2 / n^2,   -4 X - 4 Y = -(3/2) F s^2 / n^2,
   so
       x_p = (epsilon a s^2 / 4) cos 2u,   y_p = (epsilon a s^2 / 8) sin 2u.
4. The normal and node variations come from Gauss's equations, di/dt = (r cos u / h) a_N and
   dOmega/dt = (r sin u / (h s)) a_N, integrated over u with zero mean:
       delta_i = (3 epsilon / 4) s c cos 2u,   delta_Omega = (3 epsilon / 4) c sin 2u.
   (The mean part of dOmega/dt is -(3/2) n epsilon c, the nodal regression.) The normal displacement
   is z_p = a (sin u delta_i - s cos u delta_Omega) = -(3/4) epsilon a s c sin u, and the along-track
   displacement gives delta_u = y_p / a - c delta_Omega = (epsilon / 8) (1 - 7 c^2) sin 2u.
5. The osculating semi-major axis of the motion follows from the linearised vis-viva relation,
   delta_a = 2 (2 n x + y') / n; for x = rho + x_p and a mean along-track rate a (theta' - n) it is
   (3/2) epsilon a s^2 cos 2u, with zero mean, as Gauss's equation gives (delta_a = (2/n) integral a_T dt).
   Its osculating eccentricity vector, in the (R, T) components of the frame rotating with the orbit,
   follows from the linearised e-vector, e_R = (3 n x + 2 y') / (a n), e_T = -x' / (a n), which gives
   the forced values
       e_R = (3/4) epsilon (3 c^2 - 1) + (5/4) epsilon s^2 cos 2u,   e_T = (1/2) epsilon s^2 sin 2u.
   The first-order terms for delta_i and delta_Omega agree with Kozai (1959) and Brouwer (1959); the
   radial term (epsilon a s^2 / 4) cos 2u with Kozai's (J2 R^2 / 4p) sin^2 i cos 2(omega + f).
6. A satellite injected on an osculating circle has osculating e = 0, so its mean (homogeneous)
   eccentricity vector is minus the forced one at injection, of size up to about 1.25 epsilon s^2 +
   0.75 epsilon |3 c^2 - 1|. It rotates at the apsidal rate (3/4) n epsilon (5 c^2 - 1) and displaces the
   satellite by x_e = -a e_R, y_e = -2 a e_T. This is why osculating-circular injection leaves a radial
   excursion of several kilometres although the 2n terms are only about 1 km.

`from_osculating_circular` maps the osculating circular state of an injection to mean elements;
`position` gives the position implied by mean elements and a mean eccentricity vector. The error that
remains is second order in epsilon plus the error of the secular rates (tests/test_shortperiod.py and
results/shortperiod_validation.csv compare it with cascade).

Angles are in radians, lengths in metres, times in seconds. Functions are elementwise JAX and jit-able.
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
from jax import Array

from orbitshare.constants import J2, MU_EARTH, R_EARTH
from orbitshare.drift import mean_motion


class Mean(NamedTuple):
    """Mean elements at epoch of one or more near-circular orbits (arrays of one shape)."""

    raan: Array  # mean node (rad)
    u: Array  # mean argument of latitude (rad)
    inc: Array  # mean inclination (rad)
    a: Array  # mean semi-major axis (m)
    e_r: Array  # mean eccentricity vector, radial component in the frame rotating with u at epoch
    e_t: Array  # ... along-track component


def broadcast(mean: Mean, shape: tuple[int, ...]) -> Mean:
    """The same mean elements with every field broadcast to `shape`."""
    return Mean(*(jnp.broadcast_to(f, shape) for f in mean))


def epsilon(a: Array | float) -> Array:
    """J2 (R / a)^2 for a semi-major axis `a` (m)."""
    return J2 * (R_EARTH / jnp.asarray(a)) ** 2


def periodic_displacement(u: Array | float, inc: Array | float, a: Array | float) -> tuple[Array, Array, Array]:
    """Short-period displacement (x, y, z) in metres along (R, T, N) at mean argument of latitude `u`.

    Zero-mean, first order in epsilon: x = (eps a s^2 / 4) cos 2u, y = (eps a s^2 / 8) sin 2u,
    z = -(3/4) eps a s c sin u. `inc` in rad, `a` (m) the mean semi-major axis.
    """
    u, inc, a = (jnp.asarray(v) for v in (u, inc, a))
    s, c, eps = jnp.sin(inc), jnp.cos(inc), epsilon(a)
    x = eps * a * s**2 / 4.0 * jnp.cos(2.0 * u)
    y = eps * a * s**2 / 8.0 * jnp.sin(2.0 * u)
    z = -0.75 * eps * a * s * c * jnp.sin(u)
    return x, y, z


def periodic_elements(u: Array | float, inc: Array | float, a: Array | float) -> tuple[Array, Array, Array, Array]:
    """Short-period variations (delta_a in m; delta_u, delta_i, delta_Omega in rad) of the osculating elements."""
    u, inc, a = (jnp.asarray(v) for v in (u, inc, a))
    s, c, eps = jnp.sin(inc), jnp.cos(inc), epsilon(a)
    d_a = 1.5 * eps * a * s**2 * jnp.cos(2.0 * u)
    d_u = eps * (1.0 - 7.0 * c**2) / 8.0 * jnp.sin(2.0 * u)
    d_i = 0.75 * eps * s * c * jnp.cos(2.0 * u)
    d_node = 0.75 * eps * c * jnp.sin(2.0 * u)
    return d_a, d_u, d_i, d_node


def apsidal_rate(a: Array | float, inc: Array | float) -> Array:
    """Secular rate of the argument of perigee (rad/s): (3/4) n eps (5 cos^2 i - 1), mean elements, small e."""
    a, inc = jnp.asarray(a), jnp.asarray(inc)
    n = jnp.sqrt(MU_EARTH / a**3)
    return 0.75 * n * epsilon(a) * (5.0 * jnp.cos(inc) ** 2 - 1.0)


def from_osculating_circular(raan: Array, u: Array, inc: Array, radius: Array) -> Mean:
    """Mean elements of a satellite whose osculating orbit at epoch is the circle of `radius` (m)
    through the node `raan`, argument of latitude `u` and inclination `inc` (rad).

    The mean semi-major axis is the radius minus the periodic delta_a; the mean node, inclination and
    phase subtract the periodic terms, and the phase also the along-track displacement of the mean
    eccentricity vector (item 6 of the module derivation).
    """
    raan, u, inc, radius = (jnp.asarray(v) for v in (raan, u, inc, radius))
    d_a, d_u, d_i, d_node = periodic_elements(u, inc, radius)
    a_mean = radius - d_a
    s2, c2 = jnp.sin(inc) ** 2, jnp.cos(inc) ** 2
    eps = epsilon(a_mean)
    e_r = -eps * (1.25 * s2 * jnp.cos(2.0 * u) + 0.75 * (3.0 * c2 - 1.0))
    e_t = -eps * 0.5 * s2 * jnp.sin(2.0 * u)
    return Mean(raan - d_node, u - d_u + 2.0 * e_t, inc - d_i, a_mean, e_r, e_t)


def u_rate(mean: Mean) -> Array:
    """Secular rate (rad/s) of the mean argument of latitude: n [1 + (3/2) eps (4 cos^2 i - 1)]."""
    n = mean_motion_array(mean.a)
    return n * (1.0 + 1.5 * epsilon(mean.a) * (4.0 * jnp.cos(mean.inc) ** 2 - 1.0))


def advance(mean: Mean, t: Array | float) -> Mean:
    """Mean elements `t` seconds after epoch, with the secular J2 rates of `drift` and the apsidal rate.

    The eccentricity vector keeps its inertial in-plane orientation up to the apsidal rotation, so its
    components in the rotating frame are re-expressed at the new argument of latitude.
    """
    t = jnp.asarray(t)
    n = mean_motion_array(mean.a)
    inc_c = jnp.cos(mean.inc)
    eps = epsilon(mean.a)
    node_rate = -1.5 * n * eps * inc_c
    w_rate = apsidal_rate(mean.a, mean.inc)
    # In-plane inertial components of the e vector at epoch (along the node line, 90 degrees ahead).
    ex = mean.e_r * jnp.cos(mean.u) - mean.e_t * jnp.sin(mean.u)
    ey = mean.e_r * jnp.sin(mean.u) + mean.e_t * jnp.cos(mean.u)
    ang = w_rate * t
    ex2 = ex * jnp.cos(ang) - ey * jnp.sin(ang)
    ey2 = ex * jnp.sin(ang) + ey * jnp.cos(ang)
    u_new = mean.u + u_rate(mean) * t
    e_r = ex2 * jnp.cos(u_new) + ey2 * jnp.sin(u_new)
    e_t = -ex2 * jnp.sin(u_new) + ey2 * jnp.cos(u_new)
    return Mean(mean.raan + node_rate * t, u_new, mean.inc, mean.a, e_r, e_t)


def mean_motion_array(a: Array) -> Array:
    """Keplerian mean motion (rad/s) for an array of semi-major axes (m)."""
    return jnp.sqrt(MU_EARTH / a**3)


def frame(raan: Array, u: Array, inc: Array) -> tuple[Array, Array, Array]:
    """Unit vectors (radial, along-track, normal), each of shape (..., 3), of a circular orbit."""
    co, so, ci, si = jnp.cos(raan), jnp.sin(raan), jnp.cos(inc), jnp.sin(inc)
    cu, su = jnp.cos(u), jnp.sin(u)
    r = jnp.stack([co * cu - so * su * ci, so * cu + co * su * ci, su * si], axis=-1)
    t = jnp.stack([-co * su - so * cu * ci, -so * su + co * cu * ci, cu * si], axis=-1)
    n = jnp.stack([so * si, -co * si, ci], axis=-1)
    return r, t, n


def displacement(mean: Mean) -> tuple[Array, Array, Array]:
    """Total displacement (x, y, z), m, along (R, T, N): mean radius offset, periodic terms, eccentricity vector."""
    x_p, y_p, z_p = periodic_displacement(mean.u, mean.inc, mean.a)
    rho = 0.75 * epsilon(mean.a) * mean.a * (1.0 - 3.0 * jnp.cos(mean.inc) ** 2)  # mean radius minus a
    return rho + x_p - mean.a * mean.e_r, y_p - 2.0 * mean.a * mean.e_t, z_p


def position(mean: Mean) -> Array:
    """Inertial position (m), shape (..., 3), implied by mean elements and the mean eccentricity vector."""
    r, t, n = frame(mean.raan, mean.u, mean.inc)
    x, y, z = displacement(mean)
    return (mean.a + x)[..., None] * r + y[..., None] * t + z[..., None] * n


def position_uncorrected(raan: Array, u: Array, inc: Array, radius: float, t: Array | float) -> Array:
    """Position of the circular orbit with the given elements taken as mean elements, advanced with the
    secular rates of `drift` (the model of `separation` and `drift` without short-period terms)."""
    raan, u, inc = (jnp.asarray(v) for v in (raan, u, inc))
    t = jnp.asarray(t)
    node_rate, u_rate = _rates(radius, inc)
    r, _, _ = frame(raan + node_rate * t, u + u_rate * t, inc)
    return radius * r


def _rates(radius: float, inc: Array) -> tuple[Array, Array]:
    n = mean_motion(radius)
    eps = J2 * (R_EARTH / radius) ** 2
    c = jnp.cos(inc)
    return -1.5 * n * eps * c, n * (1.0 + 1.5 * eps * (4.0 * c**2 - 1.0))
