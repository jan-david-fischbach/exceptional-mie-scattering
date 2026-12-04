"""Mie theory of a homogeneous sphere, restricted to what the paper needs.

Notation follows the article: `x = k0 R` is the size parameter, `idx` the
relative refractive index n~ = sqrt(eps_r) sqrt(mu_r) = n + i kappa and `mur`
the relative permeability mu_r (the permittivity follows as eps_r = idx**2 / mur).
The TE coefficients use the non-symmetric form of the article, e.g.
D_l^(b) = mu_r psi_l(n~ x) xi_l'(x) - n~ xi_l(x) psi_l'(n~ x); the paper's main text
and all figures use mu_r = 1 (the default).
psi_l(z) = z j_l(z) and xi_l(z) = z h_l^(1)(z) are the Riccati-Bessel and
Riccati-Hankel functions, and l (degree) and m (order) label the multipoles.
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
    """Evaluate complex arguments with vanishing imaginary part as real numbers:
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
# TE Mie coefficients, Eqs. (eq-mie-b) and (eq-mie-c)

def mie_b_num(x, l, idx, mur=1):
    """Numerator N_l^(b)(x) of the TE Mie coefficient b_l, Eq. (eq-mie-b)."""
    return mur * psi(l, idx * x) * psi_d(l, x) - idx * psi(l, x) * psi_d(l, idx * x)


def mie_b_den(x, l, idx, mur=1):
    """Denominator D_l^(b)(x) of the TE Mie coefficients b_l and c_l, Eqs. (eq-mie-b)
    and (eq-den-b-mu)."""
    return mur * psi(l, idx * x) * xi_d(l, x) - idx * xi(l, x) * psi_d(l, idx * x)


def mie_b(x, l, idx, mur=1):
    """TE Mie coefficient b_l = N_l^(b) / D_l^(b), Eq. (eq-mie-b)."""
    return mie_b_num(x, l, idx, mur) / mie_b_den(x, l, idx, mur)


def mie_c_num(idx, mur=1):
    """Numerator i n~ mu_r of the internal TE Mie coefficient
    c_l = i n~ mu_r / D_l^(b) (Eq. (eq-mie-c) for mu_r = 1)."""
    return 1j * idx * mur


# ----------------------------------------------------------------------------
# Fields

def te_radial_profile(l, idx, x, ri, ro, mur=1):
    """Radial profile frak{E}(r) of D_l^(b)(x) E(r), Eqs. (eq-te-field) and
    (eq-numerator-field), inside (ri = r/R <= 1) and outside (ro = r/R >= 1).

    Inside:  D_l^(b) c_l j_l(n~ x r/R)                 = i n~ mu_r j_l(n~ x r/R)
    Outside: D_l^(b) [j_l(x r/R) - b_l h_l^(1)(x r/R)] = D_l^(b) j_l(x r/R) - N_l^(b) h_l^(1)(x r/R)
    At a pole of b_l (in particular at the EP3, x = z_{l,xi}) D_l^(b) = 0, so
    that only the outgoing part -N_l^(b) h_l^(1) remains outside.
    """
    field_i = mie_c_num(idx, mur) * spherical_jn(l, idx * x * ri)
    field_o = (
        mie_b_den(x, l, idx, mur) * spherical_jn(l, x * ro)
        - mie_b_num(x, l, idx, mur) * spherical_hankel1(l, x * ro)
    )
    return field_i, field_o


def te_field_z(l, m, idx, x, xx, yy, zz, mur=1):
    """z-component of frak{E}(r) X_lm(theta, phi), Eq. (eq-numerator-field), on a
    Cartesian grid (lengths in units of R)."""
    radius = np.sqrt(xx**2 + yy**2 + zz**2)
    theta = np.arctan2(np.sqrt(xx**2 + yy**2), zz)
    phi = np.arctan2(yy, xx)

    inside = radius <= 1
    radial = np.empty(radius.shape, dtype=complex)
    radial[inside], radial[~inside] = te_radial_profile(l, idx, x, radius[inside], radius[~inside], mur)

    # X_lm is tangential: its theta component contributes -sin(theta) to e_z,
    # its phi component nothing
    x_theta = vsh_X(l, m, theta, phi)[..., 1]
    return -radial * x_theta * np.sin(theta)


# ----------------------------------------------------------------------------
# Poles

def mie_poles(n, kappa, l, k0s, domain, mur=1):
    """Poles of b_l inside `domain`, from an AAA fit sampled at `k0s`."""
    fit = diffaaable.aaa(k0s, mie_b(k0s, l, n + 1j * kappa, mur), tol=1e-8)
    poles = fit[-1]
    return poles[domain_mask(np.array(domain), poles)]


# ----------------------------------------------------------------------------
# EP3s of the TE resonances for mu_r = 1, Eq. (eq-both)

def spherical_jn_zeros(l, number):
    """First `number` positive zeros z_{l,psi} of j_l (and psi_l), ascending."""
    return np.array([float(mp.besseljzero(l + 0.5, k)) for k in range(1, number + 1)])


def spherical_hankel1_zeros(l):
    """All finite zeros z_{l,xi} of h_l^(1) (and xi_l), sorted by descending
    imaginary part, i.e. least damped first.

    Removing the factor e^{ix} / x^{l+1} reduces h_l^(1)(x) to a polynomial of
    degree l in x (DLMF 10.49.6)."""
    coefficients = [
        1j**k * math.factorial(l + k) / (math.factorial(k) * math.factorial(l - k) * 2**k)
        for k in range(l + 1)
    ]
    zeros = np.roots(coefficients)
    return zeros[np.argsort(-zeros.imag)]


def quality_factor(z_hankel):
    """Quality factor Q = -Re{z} / (2 Im{z}) of a complex size parameter z."""
    return -z_hankel.real / (2 * z_hankel.imag)


def find_EPs(ls, num_zeros_bessel=20):
    """TE EP3s of a non-magnetic sphere for each l in `ls`.

    Returns, per l, the Hankel zeros with positive real part (eta_1, eta_2, ...,
    least damped first), all Hankel zeros, the Bessel zeros (beta_1, beta_2, ...)
    and an array pairs[i, j] = (idx, z_bessel, z_hankel) for eta_{i+1} and
    beta_{j+1}, where the EP3 lies at idx = z_bessel / z_hankel and x = z_hankel.
    """
    zeros_hankel_l, all_zeros_hankel_l, zeros_bessel_l, pairs_l = {}, {}, {}, {}
    for l in ls:
        all_zeros_hankel = spherical_hankel1_zeros(l)
        zeros_hankel = all_zeros_hankel[all_zeros_hankel.real > 1e-9]
        zeros_bessel = spherical_jn_zeros(l, num_zeros_bessel)

        all_zeros_hankel_l[l] = all_zeros_hankel
        zeros_hankel_l[l] = zeros_hankel
        zeros_bessel_l[l] = zeros_bessel
        pairs_l[l] = np.array(
            [[(zb / zh, zb, zh) for zb in zeros_bessel] for zh in zeros_hankel],
            dtype=complex,
        ).reshape(len(zeros_hankel), len(zeros_bessel), 3)
    return zeros_hankel_l, all_zeros_hankel_l, zeros_bessel_l, pairs_l
