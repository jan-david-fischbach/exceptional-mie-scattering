# ---
# title: EPs in lossy spheres
# exports: null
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
# Poles around the EP3 (l=12, m=12, eta_1, beta_1) and figure main_fig.pdf 
# This notebook should take ca. 5 minutes to run (due to the high resolution of the perturbation plot)
from functools import partial
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scienceplots  # registers the 'science' style
from joblib import Parallel, delayed
from matplotlib.transforms import ScaledTranslation
from mie import domain_mask, ep3, mie_poles, te_field_z, te_radial_profile

folder = Path(__file__).parent.resolve() if '__file__' in globals() else Path.cwd()
fig_folder = folder.parent / "figures"

# %%
# The EP3 formed by eta_1 and beta_1 at l = 12, Eq. (eq-both)
l = 12
m = 12
idx_ep, x_ep = ep3(l, eta=1, beta=1)
n0, kappa0 = idx_ep.real, idx_ep.imag
print(f"EP at n={n0:.8f}, kappa={kappa0:.8f}, size parameter x={x_ep:.8f}")
print(f"Permittivity: {idx_ep**2:.8f}")

# %%
# Field slices of frak{E}_z at the EP3, Eq. (eq-numerator-field)
coords = np.linspace(-2, 2, 401)

# Both planes share the in-plane grid (u, v): (x, y) and (x, z), respectively
uu, vv = np.meshgrid(coords, coords, indexing='ij')
zeros = np.zeros_like(uu)
xy_slice = te_field_z(l, m, idx_ep, x_ep, uu, vv, zeros).real
xz_slice = te_field_z(l, m, idx_ep, x_ep, uu, zeros, vv).real

# %%
# Poles of b_l on a grid of refractive indices around the EP3, denser close to it
k0s = np.linspace(0.1, 18, 31)[:, None] + np.linspace(-6, 0, 5)[None, :]*1j
k0s = k0s.flatten()

res = 121
ext = 0.1**(1/3)
ns = np.linspace(-ext, +ext, res)**3 + n0
kappas = np.linspace(-ext, +ext, res)**3 + kappa0

get_poles = partial(mie_poles, l=l, k0s=k0s, domain=[0-6j, 15+0j])
poles_flat = Parallel(n_jobs=-1)(delayed(get_poles)(n1, kappa1) for n1 in ns for kappa1 in kappas)
# poles_at[i_n][i_k]: the poles at (ns[i_n], kappas[i_k])
poles_at = [poles_flat[i_n * len(kappas):(i_n + 1) * len(kappas)] for i_n in range(len(ns))]

# %%
# Pole trajectories along a path through parameter space: decreasing kappa at
# fixed n, starting at the EP3
path_len = 0.5 * ext**3
EP3_domain = np.array([8-5.5j, 12-1j])
i_n0 = np.argmin(np.abs(ns - n0))
i_k0 = np.argmin(np.abs(kappas - kappa0))
path_i_ks = np.flatnonzero((kappas < kappa0) & (kappas >= kappa0 - path_len))
path_kappas = kappas[path_i_ks]

# Unperturbed simple pole: the pole outside the EP3 region at the EP3 parameters
ps0 = poles_at[i_n0][i_k0]
ps0 = ps0[~domain_mask(EP3_domain, ps0)]
x_sp = ps0[np.argmin(np.abs(ps0 - (13.3-4.7j)))]

# Track the poles from the far end of the path into the EP3 by continuity
distinct_ps = np.empty((len(path_kappas), 3), dtype=complex)
simple_ps = np.empty(len(path_kappas), dtype=complex)
for step, i_k in enumerate(path_i_ks):
    ps = poles_at[i_n0][i_k]
    simple_ps[step] = ps[np.argmin(np.abs(ps - x_sp))]
    ps = ps[domain_mask(EP3_domain, ps)]
    if step == 0:
        distinct_ps[step] = ps[np.argsort(np.imag(ps))]
    else:
        distinct_ps[step] = [ps[np.argmin(np.abs(ps - p))] for p in distinct_ps[step - 1]]

# Eigenfrequency displacements |delta x| versus |delta_idx|^(1/3). Along the
# path the perturbation is purely imaginary, |delta_idx| = kappa0 - kappa.
cbrt_delta = np.append(kappa0 - path_kappas, 0)**(1/3)
disp_ep = np.abs(np.vstack([distinct_ps, [x_ep]*3]) - x_ep)
disp_sp = np.abs(np.append(simple_ps, x_sp) - x_sp)
# Leading-order trend |delta x| = slope |delta_idx|^(1/3), fitted close to the
# EP3 where all branches share the same slope
near = cbrt_delta <= 0.2**(1/3) * path_len**(1/3)
slope = np.sum(cbrt_delta[near, None] * disp_ep[near]) / (3 * np.sum(cbrt_delta[near]**2))
print(f"Cube-root fit: |delta x| = {slope:.4f} |delta_idx|^(1/3)")

# %%
# Radial profiles of the three split resonances away from the EP3
idx_split = 1.52 + 0.4j
poles_split = get_poles(idx_split.real, idx_split.imag)
poles_split = poles_split[domain_mask(np.array([7.5-5j, 13]), poles_split)]
poles_split = poles_split[np.argsort(np.imag(poles_split))]

ri = np.linspace(0.01, 1, 51)
ro = np.linspace(1, 2, 51)
profiles_split = [te_radial_profile(l, idx_split, pole, ri, ro) for pole in poles_split]

# %%
# Plotting
plt.style.use('science')
plt.rcParams['figure.dpi'] = 200

def to_color(n1, kappa1):
    """Hue: direction, saturation: distance of (n1, kappa1) from the EP3."""
    dk, dn = kappa1 - kappa0, n1 - n0
    color_rgb = np.array(plt.cm.hsv(np.arctan2(dk, dn) / (2*np.pi) + 0.5)[:3])
    alpha = (1 - np.hypot(dk, dn) / (np.sqrt(2) * 1.01 * ext**3)) ** 3
    return tuple(color_rgb * alpha + (1 - alpha)) + (1,)

# %%
# Figure main_fig.pdf
fig = plt.figure(figsize=(7, 2.2))
fig_w, fig_h = fig.get_size_inches()
sq = fig_h / fig_w  # scales a height-fraction to the width-fraction of equal physical size

width_ratios = [1.5, 0.35, 1, 0.32, 0.7]  # indices 1 and 3 are empty spacer columns
gs = fig.add_gridspec(2, 5, width_ratios=width_ratios, height_ratios=[1, 1], wspace=0, hspace=0.045)

# The top row of column 2 holds two square field profiles plus a colorbar, all
# as tall as one row. Widen column 2 so that this row exactly spans its width.
bottoms, tops, lefts, rights = gs.get_grid_positions(fig)
fld_side = (tops[0] - bottoms[0]) * fig_h
fld_gap, cax_pad, cax_w = 0.04, 0.04, 0.12  # inches
fld_row_w = 2 * fld_side + fld_gap + cax_pad + cax_w
total_w = (rights[-1] - lefts[0]) * fig_w
other_ratios = sum(width_ratios) - width_ratios[2]
width_ratios[2] = fld_row_w * other_ratios / (total_w - fld_row_w)
gs.set_width_ratios(width_ratios)

fld_gs = gs[0, 2].subgridspec(1, 5, width_ratios=[fld_side, fld_gap, fld_side, cax_pad, cax_w], wspace=0)

axs = {
    'cplx_plane': fig.add_subplot(gs[:, 0]),
    'xy_plane': fig.add_subplot(fld_gs[0, 0]),
    'xz_plane': fig.add_subplot(fld_gs[0, 2]),
    'radial_profile': fig.add_subplot(gs[1, 2]),
    'scaling': fig.add_subplot(gs[:, 4]),
}
fld_cax = fig.add_subplot(fld_gs[0, 4])

# 2D n/kappa legend inset, anchored to the top-right corner of cplx_plane
cplx_bbox = axs['cplx_plane'].get_position()
poke = 0.04
cbar_bh = 0.4 * 1.3 * cplx_bbox.height
cbar_bw = cbar_bh * sq
axs['colorbar'] = fig.add_axes(
    [cplx_bbox.x1 - cbar_bw + poke*sq, cplx_bbox.y1 + poke - cbar_bh, cbar_bw, cbar_bh]
)
axs['colorbar'].set_anchor('N')

# ------------------------------------------------------------------
# (a) poles in the complex plane, colored by their (n, kappa)
plt.sca(axs['cplx_plane'])
pole_x, pole_y, pole_colors, pole_dists = [], [], [], []
for i_n, n1 in enumerate(ns):
    for i_k, kappa1 in enumerate(kappas):
        ps = poles_at[i_n][i_k]
        pole_x.extend(ps.real)
        pole_y.extend(ps.imag)
        pole_colors.extend([to_color(n1, kappa1)] * len(ps))
        pole_dists.extend([np.hypot(n1 - n0, kappa1 - kappa0)] * len(ps))

# Draw from the inside out (smallest parameter displacements first), so that
# the overlapping markers at the center of each pole's color wheel are covered
# symmetrically by the surrounding ones. The unperturbed point itself has no
# direction (hue), so it is left out.
draw_order = np.argsort(pole_dists, kind='stable')
draw_order = draw_order[np.array(pole_dists)[draw_order] > 0]
plt.scatter(
    np.array(pole_x)[draw_order], np.array(pole_y)[draw_order],
    color=np.array(pole_colors)[draw_order],
    s=1,
    zorder=1,
    rasterized=True,
)

plot_domain = [8-6j, 15+0.1j]
plt.xlabel(r'$\Re\{x\}$')
plt.ylabel(r'$\Im\{x\}$', y=0.15, va='bottom', labelpad=-5)
plt.xlim(plot_domain[0].real, plot_domain[1].real)
plt.ylim(plot_domain[0].imag, plot_domain[1].imag)

leg_ns = np.linspace(min(ns), max(ns), 201)
leg_kappas = np.linspace(min(kappas), max(kappas), 201)
N, K = np.meshgrid(leg_ns, leg_kappas)
leg_colors = np.array([[to_color(n1, kappa1) for n1 in leg_ns[:-1]] for kappa1 in leg_kappas[:-1]])
mesh = axs['colorbar'].pcolormesh(N, K, np.zeros((len(leg_kappas)-1, len(leg_ns)-1)), shading='flat', rasterized=True)
mesh.set_array(None)
mesh.set_facecolor(leg_colors.reshape(-1, 4))

# Path through parameter space along which the trajectories in (a) and the
# displacements in (c) are evaluated: decreasing kappa at fixed n.
traj_lw = 0.8
traj_ms = 1.8
# Round outer line ends but straight dash ends (see the EP3 end cap below)
traj_caps = dict(solid_capstyle="round", dash_capstyle="butt")
cross_style = dict(marker='x', color='w', ms=3.5, mew=0.8, ls='none', zorder=3)
axs['colorbar'].plot([n0, n0], [kappa0 - path_len, kappa0], color='k', lw=traj_lw, **traj_caps)
axs['colorbar'].plot([n0], [kappa0 - path_len], 'o', color='k', ms=traj_ms)
axs['colorbar'].plot([n0], [kappa0], **cross_style)
axs['colorbar'].set_xlim(max(ns), min(ns))
axs['colorbar'].set_ylim(max(kappas), min(kappas))

for k in kappas:
    plt.axhline(k, color='k', lw=0.3, alpha=0.1)
for n in ns:
    plt.axvline(n, color='k', lw=0.3, alpha=0.1)

axs['colorbar'].yaxis.tick_right()
axs['colorbar'].yaxis.set_label_position("right")
axs['colorbar'].xaxis.tick_top()
axs['colorbar'].xaxis.set_label_position("top")
axs['colorbar'].text(0.95, 0.08, r'$\kappa$', transform=axs['colorbar'].transAxes, ha='right', va='bottom')
axs['colorbar'].text(0.08, 0.95, r'$n$', transform=axs['colorbar'].transAxes, ha='left', va='top')
axs['colorbar'].set_aspect('equal')

plt.sca(axs['cplx_plane'])
lss = [':', '--', '-.']
for i_branch, branch in enumerate(distinct_ps.T):
    # Start the dash pattern at the EP3 so that every branch begins with a dash
    branch = np.append(x_ep, branch[::-1])
    plt.plot(branch.real, branch.imag, color='k', lw=traj_lw, ls=lss[i_branch], **traj_caps)
sp_traj = np.append(simple_ps, x_sp)
plt.plot(sp_traj.real, sp_traj.imag, color='k', lw=traj_lw, ls='-', **traj_caps)
# Dots mark the far end of the path, where the trajectories start
traj_starts = np.append(distinct_ps[0], simple_ps[0])
plt.plot(traj_starts.real, traj_starts.imag, 'o', color='k', ms=traj_ms, ls='none')
# Round cap where the dashed branches meet at the EP3
plt.plot([x_ep.real], [x_ep.imag], 'o', color='k', ms=traj_lw, mew=0, ls='none')
# Crosses mark the unperturbed poles (EP3 and simple pole), from which the
# lines emanate and the displacements in (c) are measured
plt.plot([x_ep.real, x_sp.real], [x_ep.imag, x_sp.imag], **cross_style)

axs['cplx_plane'].text(10.8, -2, 'EP3', ha='center', va='center')
axs['cplx_plane'].text(x_sp.real - 0.3, x_sp.imag - 0.6, 'simple pole', ha='right', va='top')

# ------------------------------------------------------------------
# (b) radial profiles of the three split resonances away from the EP3 and
# field slices at the EP3
ax = axs['radial_profile']
for ls, (field_i, field_o) in zip(lss, profiles_split):
    ax.plot(ri, np.abs(field_i), "k", ls=ls)
    ax.plot(ro, np.abs(field_o), "k", ls=ls)

ax.axvline(1, color='k', lw=0.5)
ax.set_ylim(0, 0.35)
ax.set_xlim(0.3, 1.5)
ax.set_xlabel(r'$r/R$')
ax.set_ylabel(r'$|\mathfrak{E}(r)|$', y=0.28, labelpad=-5)

vmax = 0.1
vmin = -vmax
field_style = dict(shading='auto', vmax=vmax, vmin=vmin, cmap="RdBu", rasterized=True)
plane_label_style = dict(va='bottom', ha='right', fontsize=8, color='white', rotation=90,
                         bbox=dict(boxstyle='round,pad=0.2', facecolor='black', alpha=0.5, edgecolor='none'))
axs['xy_plane'].pcolormesh(uu, vv, xy_slice, **field_style)
axs['xy_plane'].text(0.98, 0.05, "xy-plane", transform=axs['xy_plane'].transAxes, **plane_label_style)
axs['xy_plane'].text(0.04, 1.05, r"$\Re\{\mathfrak{E}_z\}$", transform=axs['xy_plane'].transAxes,
            va='bottom', ha='left', fontsize=8, color='k')
cm = axs['xz_plane'].pcolormesh(uu, vv, xz_slice, **field_style)
axs['xz_plane'].text(0.98, 0.05, "xz-plane", transform=axs['xz_plane'].transAxes, **plane_label_style)

# The colorbar is too narrow for outside labels, so write them inside the bar,
# pulling the end labels inward so they stay within it.
fld_cbar = plt.colorbar(cm, cax=fld_cax, ticks=[vmin, 0, vmax])
fld_cbar.ax.tick_params(labelright=False)
for val, y, va, color in [(vmin, 0.03, 'bottom', 'white'), (0, 0.5, 'center', 'black'), (vmax, 0.97, 'top', 'white')]:
    fld_cax.text(0.5, y, f'{val:g}', transform=fld_cax.transAxes, rotation=90,
                 ha='center', va=va, fontsize=8, color=color)

for ax in [axs['xy_plane'], axs['xz_plane']]:
    ax.set_aspect('equal')
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.add_patch(plt.Circle((0, 0), 1, fill=False, linestyle='--', color='k', linewidth=1))

# ------------------------------------------------------------------
# (c) eigenfrequency displacement along the path
plt.sca(axs['scaling'])
x_line = np.array([0, path_len**(1/3)])
plt.plot(x_line, slope * x_line, color='0.6', lw=0.6, zorder=1)
for i_branch, d in enumerate(disp_ep.T):
    plt.plot(cbrt_delta, d, color='k', lw=1, ls=lss[i_branch], zorder=2)
plt.plot(cbrt_delta, disp_sp, color='k', lw=1, ls='-', zorder=2)
plt.xlabel(r'$|\delta \tilde{n}|^{1/3}$')
plt.xlim(0, path_len**(1/3))
plt.xticks([0.1, 0.2, 0.3])  # no 0 label, which would collide with panel (b)

# Scale the y-axis so that its ticks line up with those of the lower panel of
# (b): both axes share the bottom edge, and one major tick step of (c) (0.3)
# spans the same height as one of (b) (0.2).
step_b, step_c = 0.2, 0.3
pos_b, pos_c = axs['radial_profile'].get_position(), axs['scaling'].get_position()
lim_b = axs['radial_profile'].get_ylim()
per_height_c = (lim_b[1] - lim_b[0]) / pos_b.height * step_c / step_b
plt.ylim(0, per_height_c * pos_c.height)
axs['radial_profile'].yaxis.set_major_locator(plt.MultipleLocator(step_b))
minor_b = np.diff(axs['radial_profile'].yaxis.get_minorticklocs()).min()
axs['scaling'].yaxis.set_major_locator(plt.MultipleLocator(step_c))
axs['scaling'].yaxis.set_minor_locator(plt.MultipleLocator(minor_b * step_c / step_b))

# Label between the 0.0 and 0.3 tick labels, as in (b)
y_label = 0.5 * step_c / axs['scaling'].get_ylim()[1]
plt.ylabel(r'$|\delta x|$', y=y_label, labelpad=-5)

for ax, letter in zip([axs['cplx_plane'], axs['radial_profile'], axs['scaling']], 'abc'):
    ax.annotate(
        f" ({letter})",
        xy=(0, 1), xycoords='axes fraction',
        xytext=(0.5, -0.5), textcoords='offset fontsize',
        fontsize='medium', horizontalalignment='left', verticalalignment='top', fontfamily='serif')

fig.canvas.draw()
renderer = fig.canvas.get_renderer()
# Nudge the 0 ytick label of the right column up so it doesn't sit on the x-axis
for tick in axs['scaling'].yaxis.get_major_ticks():
    if tick.get_loc() == 0:
        lbl = tick.label1
        lbl.set_transform(lbl.get_transform() + ScaledTranslation(0, 3/72, fig.dpi_scale_trans))

def text_along_curve(ax, xs, ys, text, end_gap, offset, fontsize, offset_start=None):
    """Place `text` character by character along the curve (xs, ys), ending
    `end_gap` points before the curve's end and `offset` points above it. The
    offset can be tapered linearly from `offset_start` at the first character."""
    pt = fig.dpi / 72
    pts = ax.transData.transform(np.c_[xs, ys])
    pts = pts[np.argsort(pts[:, 0])]
    seg = np.diff(pts, axis=0)
    s = np.concatenate([[0], np.cumsum(np.hypot(*seg.T))])
    widths = []
    for ch in text:
        if ch == ' ':
            widths.append(0.33 * fontsize * pt)
        else:
            t = ax.text(0, 0, ch, fontsize=fontsize)
            widths.append(t.get_window_extent(renderer).width)
            t.remove()
    centers = s[-1] - end_gap * pt - sum(widths) + np.cumsum(widths) - np.array(widths) / 2
    offsets = np.linspace(offset if offset_start is None else offset_start, offset, len(text))
    for ch, sc, off in zip(text, centers, offsets):
        if ch == ' ':
            continue
        px, py = np.interp(sc, s, pts[:, 0]), np.interp(sc, s, pts[:, 1])
        i = min(np.searchsorted(s, sc), len(seg)) - 1
        angle = np.arctan2(seg[i, 1], seg[i, 0])
        px -= np.sin(angle) * off * pt
        py += np.cos(angle) * off * pt
        ax.text(*ax.transData.inverted().transform((px, py)), ch, fontsize=fontsize,
                rotation=np.degrees(angle), rotation_mode='anchor', ha='center', va='baseline')

text_along_curve(axs['scaling'], cbrt_delta, disp_sp, 'simple pole',
                 end_gap=4, offset=2.5, offset_start=1.5, fontsize=8)
# The three EP3 branches share a common leading-order slope: label the bundle
# once, along its upper edge
text_along_curve(axs['scaling'], cbrt_delta, disp_ep[:, 1], 'EP3',
                 end_gap=75, offset=2.5, fontsize=8)

plt.savefig(fig_folder / "main_fig.pdf", bbox_inches='tight', pad_inches=0.01, dpi=600)
