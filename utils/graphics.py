import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import pyplot as plt

from utils import configs, helper
if __package__:
    from . import configs, helper
else:
    import sys
    project_root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(project_root))
    from utils import (
        configs,
        helper,
    )

def _one_second_sample_indices(time: np.ndarray) -> np.ndarray:
    """Return indices nearest to one-second intervals in a time array."""

    sample_times = np.arange(time[0], time[-1] + 1e-12, 1.0)
    indices = np.searchsorted(time, sample_times)
    indices = np.clip(indices, 0, time.size - 1)

    # searchsorted chooses the point after a requested time. Use the previous
    # point instead when it is closer, which also supports non-uniform arrays.
    previous = np.maximum(indices - 1, 0)
    use_previous = (
            np.abs(time[previous] - sample_times)
            < np.abs(time[indices] - sample_times)
    )
    indices[use_previous] = previous[use_previous]

    return np.unique(indices)

def hill(s, k, n):
    return 1 / (1 + (s / k) ** n)


def plot_stuff(x, data, plot_cfg, ax):
    positions = plot_cfg.positions
    for p in positions:
        ax[p].plot(x[p], data[p], label=plot_cfg.labels[p])
    ax.plot()
    return ax



def plot_hill(bac_cfg):
    """Plots the hill curve 1/(1+(S/K)**n)"""
    a_st = bac_cfg.i_st
    # c_per_min = 1
    n = 6
    t = 2
    t_cfg = configs.TimeConfig(t=t, dt=0.001, unit='s')
    steps, s = helper.get_timestep(t_cfg)

    fig, ax = plt.subplots(figsize=(6, 6))
    ks = [0.1, 0.5, 1]

    for idx, k in enumerate(ks):
        i = hill(s, k, n)
        ax.plot(s, i, label=f"K={k}")
        y = hill(k, k, n)
        ax.scatter(k, y)
        if idx == len(ks) - 1:
            ax.hlines(y, xmin=0, xmax=k, colors='grey', linestyles='--')
        ax.vlines(k, ymin=0, ymax=0.5, colors='grey', linestyles='--')

    ax.grid(alpha=0.2)
    ax.set_xlim(0, 2)
    ax.set_ylim(0, 1.1)

    ax.set_xticks(ks, [fr'$K_{{{idx}}}$' for idx in range(len(ks))])
    itv = 1
    x_labels = np.linspace(0, t, int((t / itv) + 1))
    ax.set_xticks(x_labels, [str(x_label) for x_label in x_labels], minor=True)
    # ax.set_xticks([2, 2.5, 3], ['2', '2.5', '3'])
    ax.set_yticks([0, 0.5, 1], ['0', '0.5', '1'])

    ax.set(xlabel='S', ylabel='i', title=r'Hill Curve: S inhibits i')
    ax.legend()
    plt.show()

def plot_cw(time, cw_data, ax, title=None):
    ax.plot(time, cw_data)
    ax.set_yticks([0, 1], labels=['Run', 'Tumble'])
    if title is not None:
        ax.set(title=f'input={title:g}')
    ax.grid(alpha=0.3)
    return None


def main():
    b_cfg = configs.BacteriaConfig(c=1, n=6, i_st=0.3)

    plot_hill(b_cfg)


if __name__ == "__main__":
    main()


def plot_speeds(data_path, labels=None, color=0):
    """Plot saved attractant metrics over bacterial speeds.

    ``labels`` optionally selects and orders a subset of the environments in
    the saved JSON file.
    """
    data_path = Path(data_path)
    data = json.loads(data_path.read_text(encoding='utf-8'))

    speeds = np.asarray(data['speeds_um_per_s'], dtype=float)
    saved_labels = data['labels']
    if labels is None:
        labels = saved_labels
    elif isinstance(labels, str):
        labels = [labels]
    else:
        labels = list(labels)

    if speeds.ndim != 1 or speeds.size == 0:
        raise ValueError('speeds_um_per_s must be a non-empty 1D array.')
    if not np.all(np.isfinite(speeds)):
        raise ValueError('speeds_um_per_s must contain only finite values.')
    if len(saved_labels) != len(set(saved_labels)):
        raise ValueError('Saved environment labels must be unique.')

    missing_labels = [label for label in labels if label not in saved_labels]
    if missing_labels:
        missing = ', '.join(missing_labels)
        raise ValueError(f'Labels not found in {data_path}: {missing}')

    expected_shape = (len(saved_labels), speeds.size)
    metrics = {}
    for name in ('sd', 'plateau', 'rate'):
        values = np.asarray(data[name], dtype=float)
        if values.shape != expected_shape:
            raise ValueError(
                f'{name} must have shape {expected_shape}, got {values.shape}.'
            )
        if not np.all(np.isfinite(values)):
            raise ValueError(f'{name} must contain only finite values.')
        metrics[name] = values

    selected_indices = [saved_labels.index(label) for label in labels]
    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
    if color == 0:
        batch_num = 0
    elif color == 1:
        batch_num = metrics['sd'].shape[0]
        print(f'data shape ={metrics['sd'].shape[0]}')
    else:
        raise NotImplementedError
    fig, ax = plt.subplots(1, 3, sharex=True, figsize=(12, 4))
    for i, label in zip(selected_indices, labels):
        ax[0].plot(speeds, metrics['sd'][i], marker='o', label=label, color=colors[i+batch_num])
        ax[1].plot(
            speeds, metrics['plateau'][i], marker='o', label=label, color=colors[i+batch_num])
        ax[2].plot(speeds, metrics['rate'][i], marker='o', label=label, color=colors[i+batch_num])

    ax[0].set(ylabel='SD', title='SD from last 5 s', ylim=(0, 0.6))
    ax[1].set(ylabel='Mean', title='Mean from last 5 s', ylim=(0, 1))
    ax[2].set(
        ylabel='Gradient',
        title='Linear regression gradient first 5 s',
    )
    duration_s = data.get('duration_s')
    title = 'Attractant metrics'
    if duration_s is not None:
        title += f', t={duration_s:g} s'
    fig.suptitle(title)

    for axis in ax.flat:
        axis.legend(loc='upper right', frameon=False, fontsize=10)
        axis.grid(alpha=0.3)
        axis.set(xlabel=r'Bacteria speed ($\mu m/s$)')

    fig.tight_layout()
    return fig


def plot_env(env, ax_env, c_data=None, time=None):
    """
    :param env:
    :param ax_env:
    :param c_data:
    # :param time:
    :return:
    """
    env_r = env.r
    axis_values = np.linspace(-env_r, env_r, int(env_r * 2 + 1))
    x_grid, y_grid = np.meshgrid(axis_values, axis_values)
    xy_grid = np.stack((x_grid, y_grid), axis=0)
    in_dish = np.hypot(x_grid, y_grid) <= env_r
    env_conc = np.full(x_grid.shape, np.nan)
    env_conc_square = env.get_s(xy_grid)
    env_conc[in_dish] = env_conc_square[in_dish]

    field = ax_env.pcolormesh(
        x_grid,
        y_grid,
        env_conc,
        shading='auto',
        cmap='viridis',
    )
    ax_env.add_patch(
        plt.Circle((0, 0), env_r, fill=False, color='black', linewidth=1.5)
    )
    if c_data is not None:
        if c_data.ndim == 2:
            c_data = c_data[:, :, np.newaxis]

        sample_indices = (
            _one_second_sample_indices(time)
            if time is not None
            else np.arange(c_data.shape[0])
        )
        c_data = c_data[sample_indices]

        N = c_data.shape[2]
        if N <= 10:
            for bacterium_index in range(N):
                trajectory = c_data[:, :, bacterium_index]
                ax_env.plot(
                    trajectory[:, 0],
                    trajectory[:, 1],
                    color='white',
                    linewidth=0.8,
                    alpha=0.8,
                )
        ax_env.scatter(
            c_data[0, 0], c_data[0, 1],
            color='tab:green', s=30, zorder=3, label='start',
        )
        ax_env.scatter(
            c_data[-1, 0], c_data[-1, 1],
            color='tab:red', s=30, zorder=3, label='end',
        )
        ax_env.legend(loc='best')

    ax_env.set(
        xlabel='x (μm)',
        ylabel='y (μm)',
        title=f'{env.name}',
        xlim=(-env_r, env_r),
        ylim=(-env_r, env_r),
        aspect='equal',
    )
    ax_env.figure.colorbar(field, ax=ax_env, label='S')
