"""Plot the saved experiment 011 measurements without rerunning the simulation."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INK = '#20344d'
TEAL = '#007c72'
ORANGE = '#c95619'


def compare(ax, x, rows, *, path=False):
    ax.plot(x, rows.raw_dx, '--', color=ORANGE, label='GD on −S')
    ax.plot(x, rows.log_dx, color=TEAL, lw=2, label='GD on −ln S')
    sample = slice(None, None, 4 if path else 1)
    ax.errorbar(np.asarray(x)[sample], rows.dx.iloc[sample], 1.96 * rows.se_x.iloc[sample],
                fmt='o', ms=4, color=INK, capsize=3, label='Bacteria + LIF (95% CI)')


def plot_results(paths, endpoints, folder):
    folder.mkdir(exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.6), layout='constrained')
    ramp, peak, reward, scale, slope, sparse = axes.flat
    ramps = endpoints[endpoints.test.isin(['ramp', 'fit'])].sort_values('g0')
    compare(ramp, 1000 * ramps.g0, ramps)
    ramp.set(title='A   Signed ramps', xlabel='Log gradient (10⁻³ µm⁻¹)', ylabel='Mean Δx at 20 s (µm)')
    ramp.set_xticks([-8, -4, 0, 4, 8])
    left = paths[paths.name == 'left']
    compare(peak, left.t, left, path=True)
    peak.set(title='B   Gaussian, start at −180 µm', xlabel='Time (s)', ylabel='Mean Δx (µm)')
    reward.plot(left.t, left.raw_s, '--', color=ORANGE)
    reward.plot(left.t, left.log_s, color=TEAL, lw=2)
    reward.plot(left.t, left.mean_s, color=INK)
    reward.fill_between(left.t, left.mean_s - 1.96 * left.se_s,
                        left.mean_s + 1.96 * left.se_s, color=INK, alpha=0.18)
    reward.set(title='C   Gaussian, same start', xlabel='Time (s)', ylabel='Mean attractant S')
    for ax, names, title in [
        (scale, ['dim', 'plus', 'bright'], 'D   Fixed log gradient'),
        (slope, ['low', 'plus', 'high'], 'E   Fixed initial ∂S/∂x'),
    ]:
        rows = endpoints.loc[names]
        compare(ax, rows.s0, rows)
        ax.set(xscale='log', title=title, xlabel='Starting concentration', ylabel='Mean Δx at 20 s (µm)')
        ax.set_xticks(rows.s0, [f'{s:g}' for s in rows.s0])
        ax.minorticks_off()
    bins = 100 * endpoints.occupied
    sparse.barh(['LIF spike', 'Motor CW', 'GD call'],
                [bins.mean(), 100 * endpoints.cw_fraction.mean(), 100],
                color=[INK, TEAL, ORANGE], height=0.54)
    sparse.bar_label(sparse.containers[0], fmt='%.1f%%', padding=4)
    sparse.set(xlim=(0, 120), xticks=[0, 25, 50, 75, 100],
               title='F   Motor and GD activity', xlabel='Active 50 ms bins or CW time (%)')
    sparse.invert_yaxis()
    for ax in axes.flat:
        ax.spines[['right', 'top']].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis='x' if ax is sparse else 'y', color='#e5e8ec')
        ax.title.set_fontweight('bold')
        ax.title.set_color(INK)
    fig.legend(*ramp.get_legend_handles_labels(), loc='outside upper center', ncols=3, frameon=False)
    fig.savefig(folder / 'benchmark.png', dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    here = Path(__file__).resolve().parent
    plot_results(pd.read_csv(here / 'data/paths.csv'),
                 pd.read_csv(here / 'data/endpoints.csv', index_col='name'),
                 here / 'artifacts')
