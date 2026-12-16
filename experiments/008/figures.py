"""Figures for experiment 008, drawn from the saved summary tables."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter
from scipy.stats import norm

from utils import environment, helper

BLUE = '#216398'
ORANGE = '#c44b24'
TEAL = '#007969'
INK = '#223548'


def panels(titles):
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.65), layout='constrained')
    for ax, letter, title in zip(axes, 'ABC', titles):
        ax.set_title(f'{letter}   {title}', loc='left', weight='bold', pad=12)
        ax.grid(axis='y', color='#e1e7ed', linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=3)
    return fig, axes


def linear_figure(data):
    fig, (drift, spread, gradient) = panels(['AIF displacement', 'Spread on a flat field', 'Gradient displacement'])
    linear = data[data.curvature == 0]
    final = linear[linear.t == linear.t.max()].sort_values('slope')
    for speed, lr, color, marker in [(5, 500, BLUE, 'o'), (10, 1000, ORANGE, 's')]:
        rows = final[final.speed == speed]
        label = f'{speed} µm/s'
        drift.plot(1000 * rows.slope, rows.predicted_x, '--', color=color)
        drift.errorbar(1000 * rows.slope, rows.mean_x, yerr=1.96 * np.sqrt(rows.var_x / rows.n),
                       fmt=marker, ms=5, color=color, label=label, capsize=3)

        flat = linear[(linear.speed == speed) & (linear.slope == 0)]
        spread.plot(flat.t, flat.predicted_var, '--', color=color)
        spread.plot(flat.t[::4], flat.var_x[::4], marker, ms=5, color=color, label=label)

        rows = final[final.lr == lr]
        gradient.plot(1000 * rows.slope, rows.predicted_x, '--', color=color)
        gradient.plot(1000 * rows.slope, rows.mean_x, marker, ms=5, color=color, label=f'η = {lr}')

    for ax in (drift, gradient):
        ax.set(xlabel='Slope g (10⁻³ µm⁻¹)', xticks=[-4, -2, 0, 2, 4], xlim=(-4.6, 4.6))
    drift.set_ylabel('Mean x at 12 s (µm)')
    gradient.set_ylabel('x at 12 s (µm)')
    spread.set(xlabel='Time (s)', ylabel='Variance of x (µm²)', xticks=[0, 3, 6, 9, 12])
    for ax in (drift, spread, gradient):
        ax.legend(loc='upper left')
    return fig


def quadratic_figure(data, density):
    fig, (aif, gradient, pdf) = panels(['AIF approach', 'Gradient approach', 'AIF positions at 12 s'])
    quad = data[data.curvature > 0]
    for curvature, color, marker in [(4e-5, BLUE, 'o'), (8e-5, ORANGE, 's')]:
        label = f'κ = {curvature * 1e5:g} × 10⁻⁵'
        subset = quad[quad.curvature == curvature]
        for ax, rows in [(aif, subset[subset.speed == 10]), (gradient, subset[subset.lr == 1000])]:
            ax.plot(rows.t, rows.predicted_x, '--', color=color)
            pts = rows.iloc[::8]
            err = 1.96 * np.sqrt(pts.var_x / pts.n) if ax is aif else None
            ax.errorbar(pts.t, pts.mean_x, yerr=err, fmt=marker, ms=5, color=color, label=label, capsize=3)
            ax.set(xlabel='Time (s)', xticks=[0, 3, 6, 9, 12])
    aif.set_ylabel('Mean x (µm)')
    gradient.set_ylabel('x (µm)')
    grid = np.linspace(-100, 50, 400)
    for speed, color in [(5, TEAL), (10, INK)]:
        sample = density[(density.speed == speed) & (density.curvature == 8e-5)]
        row = quad[(quad.speed == speed) & (quad.curvature == 8e-5)].iloc[-1]
        pdf.step(sample.x, sample.density, where='mid', color=color, label=f'{speed} µm/s')
        pdf.plot(grid, norm.pdf(grid, row.predicted_x, np.sqrt(row.predicted_var)), '--', color=color)
    pdf.axvline(0, color='#96a6b5', lw=1)
    pdf.set(xlabel='x (µm)', ylabel='Probability density (µm⁻¹)', xlim=(-100, 45), ylim=(0, 0.047))
    aif.legend(loc='upper left')
    gradient.legend(loc='upper left')
    pdf.legend(loc='upper right')
    return fig


def peak_figure(data, cfg):
    fig, (profile, hits, residence) = panels(['Two peaks on a flat field', 'Escape and discovery', 'First stay at the high peak'])
    x = np.linspace(-cfg.r_um, cfg.r_um, 1001)
    env = environment.build_env(cfg)
    s = env.get_s([x, np.zeros_like(x)])
    profile.fill_between(x, cfg.base, s, color=TEAL, alpha=0.12)
    profile.plot(x, s, color=TEAL)
    core = cfg.global_radius / 2
    profile.axvspan(cfg.global_x - core, cfg.global_x + core, color=ORANGE, alpha=0.15)
    for pos, height in [(cfg.local_x, cfg.local_height), (0, cfg.base), (cfg.global_x, cfg.s_max)]:
        profile.plot(pos, height, 'o', color=INK, ms=5)
    profile.set(xlabel='x at y = 0 (µm)', ylabel='Attractant S', xlim=(-100, 100), ylim=(0, 1.1),
                xticks=[-80, -40, 0, 40, 80])

    sensory = data[data.k > 0]
    local = sensory[sensory.x0 == cfg.local_x]
    flat = sensory[sensory.x0 == 0]
    high = sensory[sensory.x0 == cfg.global_x]
    for rows, key, color, marker, label in [
        (local, 'left_local_10s', BLUE, 'o', 'Exit from local'),
        (flat, 'reached_core', TEAL, '^', 'Core from slab'),
        (local, 'reached_core', ORANGE, 's', 'Core from local'),
    ]:
        hits.errorbar(rows.f_target, rows[key], yerr=1.96 * rows[key + '_se'], fmt=marker + '-',
                      color=color, label=label, ms=5, capsize=3)
    hits.yaxis.set_major_formatter(PercentFormatter(1))
    hits.set(ylabel='Fraction of trials', ylim=(-0.03, 0.8))
    hits.legend(loc='upper right')
    residence.errorbar(high.f_target, high.global_residence_s, yerr=1.96 * high.global_residence_s_se,
                       fmt='o-', color=BLUE, ms=5, capsize=3)
    blind = data[(data.k == 0) & (data.x0 == cfg.global_x)]
    residence.errorbar(blind.f_target, blind.global_residence_s, yerr=1.96 * blind.global_residence_s_se,
                       fmt='D', color=INK, label='No sensing', ms=5, capsize=3)
    residence.set(ylabel='Mean time to exit (s)', ylim=(0, None))
    residence.legend(loc='lower left')
    for ax in (hits, residence):
        ax.set_xscale('log', base=2)
        ax.set_xticks(high.f_target, labels=[f'{f:g}' for f in high.f_target])
        ax.set_xlabel(r'Adaptation parameter $f_{\mathrm{target}}$ (s⁻¹)')
    return fig


def plot_results(output_dir, smooth, density, peaks, cfg):
    with plt.rc_context({
        'axes.spines.right': False, 'axes.spines.top': False, 'axes.edgecolor': '#8999a6',
        'text.color': INK, 'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK,
        'legend.frameon': False, 'legend.fontsize': 9, 'legend.handlelength': 1.5,
        'font.size': 10, 'lines.linewidth': 1.7,
    }):
        for name, fig in [
            ('linear', linear_figure(smooth)),
            ('quadratic', quadratic_figure(smooth, density)),
            ('peaks', peak_figure(peaks, cfg)),
        ]:
            helper.save_figure(fig, name, output_dir)
            plt.close(fig)
