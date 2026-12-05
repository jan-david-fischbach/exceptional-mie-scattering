# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     default_lexer: ipython3
#     formats: ipynb,py:percent
#     root_level_metadata_filter: -title,-exports,-parts,-kind,-date
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.5
#   kernelspec:
#     display_name: 04_exceptional_mie_scattering (3.13.15)
#     language: python
#     name: python3
# ---

# %%
# Analytical EP3s of the TE resonances of a non-magnetic sphere and the
# figures EP_locations.pdf and Radial_Profiles.pdf
from pathlib import Path

import matplotlib.pyplot as plt
import mpmath as mp
import numpy as np
import scienceplots  # registers the 'science' style
from mie import positive, quality_factor, spherical_hankel1_zeros, spherical_jn_zeros, te_radial_profile

folder = Path(__file__).parent.resolve() if '__file__' in globals() else Path.cwd()
fig_folder = folder.parent / "figures"

# %%
# EP3 locations, Eq. (eq-both): Hankel roots z_{l,xi} (eta_i) fix the size
# parameter x = z_{l,xi}, Bessel roots z_{l,psi} (beta_j) the refractive index
# idx = z_{l,psi} / z_{l,xi}.
ls_locations = np.arange(1, 15)
# pad_ell extra ells beyond the displayed range, so that the lines connecting
# the roots across l in EP_locations.pdf extend past the last displayed root
pad_ell = 2
ls_pad = np.arange(ls_locations.min(), ls_locations.max() + 1 + pad_ell)

all_zeros_hankel_l = {l: spherical_hankel1_zeros(l) for l in ls_pad}
zeros_hankel_l = {l: positive(all_zeros_hankel_l[l]) for l in ls_pad}  # eta_1, eta_2, ...
zeros_bessel_l = {l: spherical_jn_zeros(l) for l in ls_pad}  # beta_1, beta_2, ...
# Refractive indices of all EP3s, idx[i, j] for eta_{i+1} and beta_{j+1}
idx_l = {l: zeros_bessel_l[l][None, :] / zeros_hankel_l[l][:, None] for l in ls_pad}

# Quality factors Q = -Re{z_{l,xi}} / (2 Im{z_{l,xi}}), one per Hankel root
q_l = {l: quality_factor(zeros_hankel_l[l]) for l in ls_pad}

# %%
# Asymptotic quality factor of the least damped Hankel roots (eta_1), see the
# appendix: z_{l,xi} ~ Lambda + 2^{-1/3} |a_1| e^{-2 pi i/3} Lambda^{1/3}, Lambda = l + 1/2
a1 = float(mp.airyaizero(1))
z_coefficient = 2**(-1/3) * abs(a1) * np.exp(-2j * np.pi / 3)
q_prefactor = -1 / (2 * z_coefficient.imag)
print(f"Re{{z}} ~ Lambda {z_coefficient.real:+.3f} Lambda^(1/3), Im{{z}} ~ {z_coefficient.imag:.3f} Lambda^(1/3)")
print(f"Q ~ {q_prefactor:.4f} Lambda^(2/3)")

l_check = 80
Lambda = l_check + 0.5
z_exact = complex(mp.findroot(lambda z: mp.hankel1(Lambda, z), Lambda + z_coefficient * Lambda**(1/3)))
q_exact = quality_factor(z_exact)
q_asymptotic = q_prefactor * Lambda**(2/3)
print(f"l = {l_check}: Q = {q_exact:.4f} (exact), {q_asymptotic:.4f} (asymptotic), deviation {q_asymptotic / q_exact - 1:.1%}")
idx_check = zeros_bessel_l[1][0] / z_exact  # any Bessel root, it only sets |idx|
print(f"         tan(delta) = {np.tan(2 * np.angle(idx_check)):.5f}, 1/Q = {1 / q_exact:.5f}")

q_target = 100
Lambda_target = (q_target / q_prefactor)**(3/2)
x_target = Lambda_target + z_coefficient.real * Lambda_target**(1/3)
print(f"Q = {q_target}: l = {Lambda_target - 0.5:.3g}, R = x / (2 pi) lambda = {x_target / (2 * np.pi):.0f} lambda")

# %%
# Radial profiles frak{E}(r) at the EP3s, Eq. (eq-numerator-field), for the
# first num_han Hankel roots (eta_i) and num_bes Bessel roots (beta_j)
num_han = 4
num_bes = 3
ls_profiles = np.arange(1, 9)
ri = np.linspace(0.01, 1, 401)
ro = np.linspace(1, 2, 401)

profiles = {
    (l, i_han, i_bes): te_radial_profile(l, z_bessel / z_hankel, z_hankel, ri, ro)
    for l in ls_profiles
    for i_han, z_hankel in enumerate(zeros_hankel_l[l][:num_han])
    for i_bes, z_bessel in enumerate(zeros_bessel_l[l][:num_bes])
}

# %%
# Plotting
plt.style.use('science')

def colors_and_sm(ls):
    """Discrete viridis colors per l and a matching ScalarMappable for colorbars."""
    colors = plt.cm.viridis(np.linspace(0, 1, len(ls)))
    cmap = plt.matplotlib.colors.ListedColormap(colors)
    norm = plt.matplotlib.colors.BoundaryNorm(np.arange(len(ls) + 1) + 0.5, cmap.N + 1)
    return colors, plt.cm.ScalarMappable(cmap=cmap, norm=norm)

# %%
# Figure EP_locations.pdf
fig = plt.figure(figsize=(3.4, 3), constrained_layout=True)
# constrained layout ignores gridspec spacing; set it on the engine instead
fig.get_layout_engine().set(w_pad=0.03, wspace=0.0, hspace=0.0)
gs = fig.add_gridspec(2, 2)
axs = np.array([[fig.add_subplot(gs[i, j]) for j in range(2)] for i in range(2)])

size = 4
ls = ls_locations
lticks = np.arange(1, len(ls)+1)[::2]
# Common x position (axes fraction) of the y-labels per column, so they line
# up within each column. The right column labels sit in gaps between the tick
# labels, the tall left column labels just outside of them.
ylabel_x_left = -0.09
ylabel_x_right = -0.045

colors, sm = colors_and_sm(ls)

# ------------------------------------------------------------------
# (a) Hankel zeros
ax = axs[0, 0]
ax.set_xlabel(r'$\Re\{z_{\ell, \xi}\}$')
ax.set_ylabel(r'$\Im\{z_{\ell, \xi}\}$')
ax.yaxis.set_label_coords(ylabel_x_left, 0.85)

for color, l in zip(colors, ls):
    ax.scatter(all_zeros_hankel_l[l].real, all_zeros_hankel_l[l].imag, color='gray', s=size - 0.2)
    ax.scatter(zeros_hankel_l[l].real, zeros_hankel_l[l].imag, color=color, s=size)

# Keep the autoscaled left edge (from the scatter data above) but fix the
# right edge at 18.
han_xlim = (ax.get_xlim()[0], 18)
ax.set_xlim(*han_xlim)
# Fix the range set by the scatter data above before adding the (further
# reaching) connecting lines and labels below, so they get clipped to it
# instead of growing the view.
ax.set_ylim(*ax.get_ylim())

# Lines connecting the hankel zeros of equal rank (eta_1, eta_2, ..., sorted
# by descending imaginary part) across l -- one line per column of the
# radial-profile figure. Only the first num_han_labeled lines are labeled,
# directly at their end.
num_han_ranks = max(len(zeros_hankel_l[l]) for l in ls)
num_han_labeled = 4

for rank in range(num_han_ranks):
    zs_rank = np.array([zeros_hankel_l[l][rank] for l in ls_pad if len(zeros_hankel_l[l]) > rank])
    ax.plot(zs_rank.real, zs_rank.imag, color='k', lw=0.5, ls='-', zorder=0)

    if rank >= num_han_labeled:
        continue
    ax.annotate(
        fr'$\eta_{{{rank + 1}}}$',
        xy=(zs_rank[-1].real, zs_rank[-1].imag), xycoords='data',
        xytext=(1.5, 0), textcoords='offset points',
        fontsize=5, horizontalalignment='left', verticalalignment='center', clip_on=True,
    )

# Analytical hankel zero for l=2: (sqrt(3) - 3i)/2
special_zero = zeros_hankel_l[2][0]
ax.annotate(
    r'$\frac{\sqrt{3} - 3\mathrm{i}}{2}$',
    xy=(special_zero.real, special_zero.imag), xycoords='data',
    xytext=(han_xlim[1] - 3, -1.6), textcoords='data',
    fontsize=5, horizontalalignment='right', verticalalignment='center', clip_on=True,
    arrowprops=dict(arrowstyle='-', lw=0.4, color='k'),
)

# ------------------------------------------------------------------
# (b) Bessel zeros
ax = axs[0, 1]
ax.set_xlabel(r'$\tilde n x = z_{\ell, \psi}$')
ax.set_ylabel(r'$\ell$', loc='top')
ax.yaxis.set_label_coords(ylabel_x_right, 1.03)
ax.tick_params(axis='x', which='both', top=False)

for color, l in zip(colors, ls):
    ax.scatter(zeros_bessel_l[l], np.full_like(zeros_bessel_l[l], l), color=color, s=size)

ax.set_yticks(lticks)
ax.set_xlim(0, 40)
ax.set_ylim(*ax.get_ylim())
bes_ytop = ax.get_ylim()[1]

# Lines connecting the bessel zeros of equal rank (rows of the radial-profile
# figure: beta_1, beta_2, ...) across l, for all computed ranks. Only the first num_bes_labeled are
# labeled, slightly above the panel and spread out with a minimum horizontal
# gap. Their leader lines start where the line crosses the top boundary
# (l = bes_ytop), interpolated between the two straddling ells.
num_bes_ranks = min(len(zeros_bessel_l[l]) for l in ls_pad)
num_bes_labeled = 4
l_below = int(np.floor(bes_ytop))
frac_above = bes_ytop - l_below

label_y_frac = 1.04
min_label_gap = 3.0
prev_label_x = None
for rank in range(num_bes_ranks):
    zeros_rank = np.array([zeros_bessel_l[l][rank] for l in ls_pad])
    ax.plot(zeros_rank, ls_pad, color='k', lw=0.5, ls='-', zorder=0)

    if rank >= num_bes_labeled:
        continue
    x_below = zeros_bessel_l[l_below][rank]
    boundary_x = x_below + frac_above * (zeros_bessel_l[l_below + 1][rank] - x_below)
    label_x = boundary_x if prev_label_x is None else max(boundary_x, prev_label_x + min_label_gap)
    prev_label_x = label_x
    ax.annotate(
        fr'$\beta_{{{rank + 1}}}$',
        xy=(boundary_x, bes_ytop), xycoords='data',
        xytext=(label_x, label_y_frac), textcoords=('data', 'axes fraction'),
        fontsize=5, horizontalalignment='center', verticalalignment='bottom', clip_on=False,
        arrowprops=dict(arrowstyle='-', lw=0.3, color='k', shrinkA=0, shrinkB=2),
    )

# ------------------------------------------------------------------
# (c) refractive indices and (d) quality factors of the EPs
ax_idx, ax_q = axs[1, 0], axs[1, 1]
ax_idx.set_xlabel(r'$n$')
ax_idx.set_ylabel(r'$\kappa$')
ax_idx.yaxis.set_label_coords(ylabel_x_left, 0.75)
ax_idx.set_xlim(0, 4)
ax_idx.set_ylim(0, 4)

ls_q = [l for l in ls if len(zeros_hankel_l[l]) > 0]
for color, l in zip(colors, ls):
    idxs = idx_l[l].flatten()
    ax_idx.scatter(idxs.real, idxs.imag, color=color, s=size)
    ax_q.scatter(np.full_like(q_l[l], l), q_l[l], s=size, color=color)

ax_q.set_ylabel(r'$Q$')
ax_q.yaxis.set_label_coords(ylabel_x_right, 0.75)
ax_q.set_xlabel(r'$\ell$')
# Set the ticks before the line, whose autoscaling then trims the xlim again
ax_q.set_xticks(lticks)
# Highest quality factor per l (eta_1)
ax_q.plot(ls_q, [q_l[l][0] for l in ls_q], color='black', linestyle='--', linewidth=0.5)

# Panel labels: left column in the bottom-left corner, right column in the
# top-left corner
for ax, letter in zip(axs.flatten(), 'abcd'):
    if ax in axs[:, 0]:
        xy, xytext, va = (0, 0), (0.5, 0.5), 'bottom'
    else:
        xy, xytext, va = (0, 1), (0.5, -0.5), 'top'
    ax.annotate(
        f"({letter})",
        xy=xy, xycoords='axes fraction',
        xytext=xytext, textcoords='offset fontsize',
        fontsize='medium', horizontalalignment='left', verticalalignment=va,
        fontfamily='serif')

plt.savefig(fig_folder / 'EP_locations.pdf', bbox_inches='tight', pad_inches=0.01)

# %%
# Figure Radial_Profiles.pdf: |frak{E}(r)| at the EPs, rows are Bessel zeros,
# columns Hankel zeros
ls = ls_profiles
colors, sm = colors_and_sm(ls)

col_labels = [fr'$\eta_{i+1}$' for i in range(num_han)]
row_labels = [fr'$\beta_{i+1}$' for i in range(num_bes)]
# Fully opaque shades: gray per row (Bessel zero), blue per column (Hankel zero)
row_bg_colors = plt.cm.Greys(np.linspace(0.25, 0.5, num_bes))
col_bg_colors = plt.cm.Blues(np.linspace(0.25, 0.5, num_han))

fig = plt.figure(figsize=(7, 2.2), constrained_layout=True)
fig.get_layout_engine().set(h_pad=0.005, hspace=0.0)
gs = fig.add_gridspec(
    num_bes + 1, num_han + 1,
    width_ratios=[0.05] + [1] * num_han,
    height_ratios=[0.25] + [1] * num_bes,
)

axs = np.empty((num_bes, num_han), dtype=object)
for idx_bes in range(num_bes):
    for idx_han in range(num_han):
        axs[idx_bes, idx_han] = fig.add_subplot(gs[idx_bes + 1, idx_han + 1], sharex=axs[0, 0], sharey=axs[0, 0])
        axs[idx_bes, idx_han].set_facecolor("none")

col_header_axes = []
for idx_han, label in enumerate(col_labels):
    ax = fig.add_subplot(gs[0, idx_han + 1])
    ax.axis("off")
    ax.text(0.75, 0.6, label, ha="center", va="center", fontsize=10, fontweight="bold")
    col_header_axes.append(ax)

row_label_axes = []
for idx_bes, label in enumerate(row_labels):
    ax = fig.add_subplot(gs[idx_bes + 1, 0])
    ax.axis("off")
    ax.annotate(label, (0, 0.9), xytext=(3, 0), textcoords="offset points", ha="left", va="top", fontsize=10, fontweight="bold", annotation_clip=False)
    row_label_axes.append(ax)

axs[0, 0].set_xlim(0, 2)
axs[0, 0].set_ylim(0, 3)
fig.supxlabel(r'$r/R$', x=0.98, ha="right", y=0.015)
axs[-1, 0].set_ylabel(r'$|\mathfrak{E}(r)|$', loc="bottom")
axs[-1, 0].yaxis.label.set_y(0.04)

plt.colorbar(sm, ax=list(axs.flatten()), ticks=ls[::2], shrink=0.5, label=r'$\ell$', pad=0.02)

for (l, idx_han, idx_bes), (field_i, field_o) in profiles.items():
    color = colors[l - ls[0]]
    axs[idx_bes, idx_han].plot(ri, np.abs(field_i), color=color)
    axs[idx_bes, idx_han].plot(ro, np.abs(field_o), color=color)

for (idx_bes, idx_han), ax in np.ndenumerate(axs):
    ax.axhline(0, color='k', lw=0.3, ls='-', zorder=2)
    ax.axvline(1, color='k', lw=0.5, ls='--', zorder=2)
    if idx_bes < num_bes - 1:
        ax.tick_params(labelbottom=False)
    if idx_han > 0:
        ax.tick_params(labelleft=False)

# Weaved background, drawn as figure-spanning bands so the weave is
# continuous through the gaps instead of being chopped up per panel: row
# strips run the full width (through the row label), column strips (drawn on
# top, right half only = r/R > 1, outside the sphere) run the full height
# (through the column header).
fig.canvas.draw()
# Freeze the layout so the axes don't move under the bands at savefig
fig.set_layout_engine("none")

# Push the 0 tick labels up so they sit fully inside the row background
for ax in axs[:, 0]:
    for tick in ax.yaxis.get_major_ticks():
        if tick.get_loc() == 0:
            tick.label1.set_verticalalignment("bottom")

# The row strips only extend about half way from the axes to the label
# column, but always far enough to contain the y-label
ylabel_x0 = fig.transFigure.inverted().transform(axs[-1, 0].yaxis.label.get_window_extent().p0)[0]
x0 = min(
    0.5 * (row_label_axes[0].get_position().x0 + axs[0, 0].get_position().x0),
    ylabel_x0 - 0.005,
)
for idx_bes in range(num_bes):
    row_axes = axs[idx_bes, :]
    label_bbox = row_label_axes[idx_bes].get_position()
    x1 = row_axes[-1].get_position().x1
    y0 = min(ax.get_position().y0 for ax in row_axes)
    y1 = max(ax.get_position().y1 for ax in row_axes)
    fig.add_artist(plt.Rectangle(
        (x0, y0), x1 - x0, y1 - y0,
        transform=fig.transFigure, facecolor=row_bg_colors[idx_bes], zorder=-0.1, clip_on=False,
    ))
    # keep the row label at the (new) left edge of the strip
    row_label_axes[idx_bes].texts[0].xy = ((x0 - label_bbox.x0) / label_bbox.width, 0.9)

for idx_han in range(num_han):
    col_axes = axs[:, idx_han]
    bbox0 = col_axes[0].get_position()
    cx0 = bbox0.x0 + 0.5 * bbox0.width  # r/R == 1 sits at the midpoint (xlim is 0..2)
    y0 = min(ax.get_position().y0 for ax in col_axes)
    y1 = col_header_axes[idx_han].get_position().y1
    fig.add_artist(plt.Rectangle(
        (cx0, y0), bbox0.x1 - cx0, y1 - y0,
        transform=fig.transFigure, facecolor=col_bg_colors[idx_han], zorder=-0.05, clip_on=False,
    ))

plt.savefig(fig_folder / 'Radial_Profiles.pdf', bbox_inches='tight', pad_inches=0.01)
