"""Mie theory of a homogeneous non-magnetic sphere, restricted to what the paper needs.

Notation follows the article: `x = k0 R` is the size parameter and `idx` the
relative refractive index n~ = n + i kappa. psi_l(z) = z j_l(z) and
xi_l(z) = z h_l^(1)(z) are the Riccati-Bessel and Riccati-Hankel functions, and
l (degree) and m (order) label the multipoles.
"""
import math

import diffaaable
import mpmath as mp
import numpy as np
from diffaaable.adaptive import domain_mask
from treaaams.special import (
    spherical_hankel1, spherical_hankel1_d, spherical_jn, spherical_jn_d, vsh_X,
)


# ----------------------------------------------------------------------------
# Riccati-Bessel and Riccati-Hankel functions and their derivatives

def _real_axis_safe(f):
    """Evaluate complex arguments with vanishing imaginary part as real numbers.
    scipy's complex path returns nan at some roots of j_l (e.g. l = 12,
    z = 32.0967...), which are exactly the arguments n~ x at the EP3s."""
    def wrapped(l, z):
        z = np.asarray(z)
        if not np.iscomplexobj(z) or not np.any(z.imag == 0):
            return f(l, z)
        on_axis = z.imag == 0
        out = np.asarray(f(l, z), dtype=complex)
        out[on_axis] = f(l, z.real[on_axis])
        return out
    return wrapped

spherical_jn = _real_axis_safe(spherical_jn)
spherical_jn_d = _real_axis_safe(spherical_jn_d)

def psi(l, z):
    return z * spherical_jn(l, z)

def psi_d(l, z):
    return spherical_jn(l, z) + z * spherical_jn_d(l, z)

def xi(l, z):
    return z * spherical_hankel1(l, z)

def xi_d(l, z):
    return spherical_hankel1(l, z) + z * spherical_hankel1_d(l, z)


# ----------------------------------------------------------------------------
# TE Mie coefficient b_l = N_l^(b) / D_l^(b), Eq. (eq-mie-b)

def mie_b_num(x, l, idx):
    """Numerator N_l^(b)(x) = psi_l(n~ x) psi_l'(x) - n~ psi_l(x) psi_l'(n~ x)."""
    return psi(l, idx * x) * psi_d(l, x) - idx * psi(l, x) * psi_d(l, idx * x)


def mie_b_den(x, l, idx):
    """Denominator D_l^(b)(x) = psi_l(n~ x) xi_l'(x) - n~ xi_l(x) psi_l'(n~ x)."""
    return psi(l, idx * x) * xi_d(l, x) - idx * xi(l, x) * psi_d(l, idx * x)


def mie_b(x, l, idx):
    return mie_b_num(x, l, idx) / mie_b_den(x, l, idx)


# ----------------------------------------------------------------------------
# Fields

def te_radial_profile(l, idx, x, ri, ro):
    """Radial profile frak{E}(r) of D_l^(b)(x) E(r), Eqs. (eq-te-field) and
    (eq-numerator-field), inside (ri = r/R <= 1) and outside (ro = r/R >= 1).

    Inside:  D_l^(b) c_l j_l(n~ x r/R)                 = i n~ j_l(n~ x r/R)
    Outside: D_l^(b) [j_l(x r/R) - b_l h_l^(1)(x r/R)] = D_l^(b) j_l(x r/R) - N_l^(b) h_l^(1)(x r/R)
    At a pole of b_l (in particular at the EP3, x = z_{l,xi}) D_l^(b) = 0, so
    that only the outgoing part -N_l^(b) h_l^(1) remains outside.
    """
    field_i = 1j * idx * spherical_jn(l, idx * x * ri)
    field_o = mie_b_den(x, l, idx) * spherical_jn(l, x * ro) - mie_b_num(x, l, idx) * spherical_hankel1(l, x * ro)
    return field_i, field_o


def te_field_z(l, m, idx, x, xx, yy, zz):
    """z-component of frak{E}(r) X_lm(theta, phi), Eq. (eq-numerator-field), on a
    Cartesian grid (lengths in units of R)."""
    radius = np.sqrt(xx**2 + yy**2 + zz**2)
    theta = np.arctan2(np.sqrt(xx**2 + yy**2), zz)
    phi = np.arctan2(yy, xx)

    inside = radius <= 1
    radial = np.empty(radius.shape, dtype=complex)
    radial[inside], radial[~inside] = te_radial_profile(l, idx, x, radius[inside], radius[~inside])

    # X_lm is tangential: its theta component contributes -sin(theta) to e_z,
    # its phi component nothing
    x_theta = vsh_X(l, m, theta, phi)[..., 1]
    return -radial * x_theta * np.sin(theta)


# ----------------------------------------------------------------------------
# Poles

def mie_poles(n, kappa, l, k0s, domain):
    """Poles of b_l inside `domain`, from an AAA fit sampled at `k0s`."""
    poles = diffaaable.aaa(k0s, mie_b(k0s, l, n + 1j * kappa), tol=1e-8)[-1]
    return poles[domain_mask(np.array(domain), poles)]


# ----------------------------------------------------------------------------
# EP3s of the TE resonances, Eq. (eq-both): idx = z_{l,psi} / z_{l,xi}, x = z_{l,xi}

def spherical_jn_zeros(l, number=20):
    """First `number` positive zeros z_{l,psi} of j_l (and psi_l), i.e. beta_1, beta_2, ..."""
    return np.array([float(mp.besseljzero(l + 0.5, k)) for k in range(1, number + 1)])


def spherical_hankel1_zeros(l):
    """All finite zeros z_{l,xi} of h_l^(1) (and xi_l), least damped first.

    Removing the factor e^{ix} / x^{l+1} reduces h_l^(1)(x) to a polynomial of
    degree l in x (DLMF 10.49.6)."""
    coefficients = [
        1j**k * math.factorial(l + k) / (math.factorial(k) * math.factorial(l - k) * 2**k)
        for k in range(l + 1)
    ]
    zeros = np.roots(coefficients)
    return zeros[np.argsort(-zeros.imag)]


def positive(zeros):
    """The zeros with positive real part (eta_1, eta_2, ...)."""
    return zeros[zeros.real > 1e-9]


def ep3(l, eta=1, beta=1):
    """Refractive index and size parameter of the EP3 formed by the Hankel zero
    eta_{eta} and the Bessel zero beta_{beta}."""
    z_hankel = positive(spherical_hankel1_zeros(l))[eta - 1]
    z_bessel = spherical_jn_zeros(l, beta)[beta - 1]
    return z_bessel / z_hankel, z_hankel


def quality_factor(z):
    """Quality factor Q = -Re{z} / (2 Im{z}) of a complex size parameter z."""
    return -z.real / (2 * z.imag)
