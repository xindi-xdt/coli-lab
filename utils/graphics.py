import json
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt

from utils import motor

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


def plot_speeds(data_path, labels=None, color=0, x_name='speed'):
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
        ax[0].plot(speeds, metrics['sd'][i], marker='o', label=label, color=colors[i + batch_num])
        ax[1].plot(
            speeds, metrics['plateau'][i], marker='o', label=label, color=colors[i + batch_num])
        ax[2].plot(speeds, metrics['rate'][i], marker='o', label=label, color=colors[i + batch_num])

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
        if data.get('dur_s_slow') and np.any(speeds <= 5):
            title += ' for speeds > 5 μm/s'
    fig.suptitle(title)

    xlabel = r'Bacteria speed ($\mu m/s$)' if x_name == 'speed' else 'i_st'

    for axis in ax.flat:
        axis.legend(loc='upper right', frameon=False, fontsize=10)
        axis.grid(alpha=0.3)
        axis.set(xlabel=xlabel)

    fig.tight_layout()
    return fig


def plot_1d_env(env, ax_env, dash=False):
    """Plot a spatial profile and return the sampled positions and concentrations."""
    x = np.linspace(0, env.x, int(env.x * 10) + 1)
    s = env.get_s(x)
    ax_env.plot(x, s, linestyle='--' if dash else '-', label='S(x)')
    ax_env.set(ylim=(-0.05, 1.05))
    return x, s


def plot_1d_traversals(envs, speeds):
    """Show each field above its constant-speed traces from x=0 to the far edge."""
    if any(v <= 0 for v in speeds):
        raise ValueError('Traversal speeds must be positive.')

    fig, ax = plt.subplots(2, len(envs), sharex='row', sharey=True, squeeze=False,
                           figsize=(5 * len(envs), 6), layout='constrained')
    for col, env in enumerate(envs):
        spatial, temporal = ax[:, col]
        x, s = plot_1d_env(env, spatial)
        spatial.set(title=env.name, xlabel='Position (µm)')
        for i, v in enumerate(speeds):
            # Reuse the spatial samples at their arrival times, t = x / v.
            temporal.plot(x / v, s, ls='--' if i % 2 else '-', label=f'{v:g} µm/s',
                          marker='o', markevery=[-1], markersize=5)
        temporal.set_xlabel('Time (s)')
        temporal.legend(loc='lower right')
        for panel in (spatial, temporal):
            panel.grid(alpha=0.25)
            panel.set_xlim(left=0)
    ax[0, 0].set_ylabel('Attractant S(x)')
    ax[1, 0].set_ylabel('Attractant S(t)')
    return fig


def plot_bacteria_traces(time, responses, speeds=None):
    """Plot one column per input condition, optionally labeling traces by speed."""
    rows = [('s', 'Attractant S'), ('k', 'Threshold K'), ('i', 'Activity i'),
            ('m', 'LIF voltage M'), ('cw', 'Motor state')]
    s_max = max(1, max(data['s'].max() for data in responses.values()))
    fig, ax = plt.subplots(len(rows), len(responses), sharex=True, squeeze=False,
                           figsize=(5.6 * len(responses), 9), layout='constrained')
    for col, (name, data) in enumerate(responses.items()):
        ax[0, col].set_title(name)
        for row, (key, label) in enumerate(rows):
            panel = ax[row, col]
            for j, trace in enumerate(data[key].T):
                label_text = f'{speeds[j]:g} µm/s' if speeds is not None else None
                panel.plot(time, trace, ls='--' if j % 2 else '-',
                           marker='o', markevery=[0], markersize=4, label=label_text)
            if col == 0:
                panel.set_ylabel(label)
            panel.grid(alpha=0.2)
            panel.ticklabel_format(axis='y', useOffset=False)
        ax[0, col].set_ylim(-0.05 * s_max, 1.05 * s_max)
        ax[2, col].set_ylim(-0.05, 1.05)
        ax[-1, col].set_yticks([0, 1], labels=['Run', 'Tumble'])
        ax[-1, col].set(xlabel='Time (s)', ylim=(-0.12, 1.12))
    ax[0, 0].margins(x=0.01)
    if speeds is not None:
        ax[0, 0].legend(loc='lower right')
    return fig


def plot_2d_env(env, ax_env, c_data=None, time=None):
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


def plot_phase_diagram(m_cfg: configs.MotorConfig, t_cfg=None, input_current=1.0):
    """Plot the FHN phase plane and stable orbit at a constant input."""
    # if m_cfg is None:
    #     m_cfg = fn_motor_config
    if t_cfg is None:
        t_cfg = configs.TimeConfig(t=10, dt=0.001, unit='s')
    if t_cfg.unit != 's':
        raise NotImplementedError('phase_diagram expects time in seconds.')

    steps, _ = helper.get_timestep(t_cfg)
    trajectory = np.zeros((steps, 2))
    m = motor.assemble_motor(m_cfg, t_cfg, input_current)
    for step in range(steps):
        trajectory[step] = m.state
        m.step(input_current)

    # Isolate the final complete cycle after the initial transient.
    tail = trajectory[steps // 2:]
    upward_crossings = np.flatnonzero(
        (tail[:-1, 0] < 0) & (tail[1:, 0] >= 0)
    ) + 1
    if upward_crossings.size >= 2:
        orbit = tail[upward_crossings[-2]:upward_crossings[-1] + 1]
    else:
        orbit = tail

    v_axis = np.linspace(-1.5, 1.5, 600)
    v_nullcline = -v_axis ** 3 + v_axis + input_current
    w_nullcline = (
            m_cfg.w0
            + m_cfg.m / (1 + np.exp(-m_cfg.k * v_axis))
    )

    v_grid, w_grid = np.meshgrid(
        np.linspace(-1.5, 1.5, 25),
        np.linspace(-1.0, 3.1, 25),
    )
    sigmoid = 1 / (1 + np.exp(-m_cfg.k * v_grid))
    dv = (-v_grid ** 3 + v_grid - w_grid + input_current) / m_cfg.tau_v
    dw = (m_cfg.m * sigmoid - w_grid + m_cfg.w0) / m_cfg.tau_w

    speed = np.hypot(dv, dw)
    dv = np.divide(dv, speed, out=np.zeros_like(dv), where=speed > 0)
    dw = np.divide(dw, speed, out=np.zeros_like(dw), where=speed > 0)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.quiver(
        v_grid, w_grid, dv, dw, color='0.75', alpha=0.8,
        angles='xy', pivot='mid', width=0.0025,
    )
    ax.plot(v_axis, v_nullcline, label='dv/dt = 0')
    ax.plot(v_axis, w_nullcline, label='dw/dt = 0')
    ax.plot(orbit[:, 0], orbit[:, 1], color='black', label='stable orbit')

    phase_indices = np.linspace(0, len(orbit) - 1, 20, endpoint=False, dtype=int)
    ax.scatter(
        orbit[phase_indices, 0], orbit[phase_indices, 1],
        s=22, color='tab:red', zorder=3, label='uniform-phase samples',
    )

    v_min, v_max = orbit[:, 0].min(), orbit[:, 0].max()
    w_min, w_max = orbit[:, 1].min(), orbit[:, 1].max()
    ax.plot(
        [v_min, v_max, v_max, v_min, v_min],
        [w_min, w_min, w_max, w_max, w_min],
        linestyle='--', color='tab:purple', alpha=0.8,
        label='orbit bounding box',
    )
    ax.set(
        xlabel='v', ylabel='w',
        title=f'FitzHugh-Nagumo phase plane at input={input_current:g}',
        xlim=(-1.5, 1.5), ylim=(-1.0, 3.1),
    )
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()

    return fig


def plot_chemotaxis(time, env, data):
    """Plot S(t) and P_tumble(t)"""
    fig, ax = plt.subplots(2, 1, sharex=True, figsize=(10, 6))

    _plot_s(time, data['s'], ax[0])
    # _plot_autocorr(time, s_mean, ax[1])
    _plot_cw(time, data['cw'], ax[1])

    fig.suptitle(f'Population chemotaxis (n={data["s"].shape[1]})')
    fig.tight_layout()

    fig_env, ax_env = plt.subplots(figsize=(6, 5))
    plot_2d_env(env, ax_env, data['c'], time=time)
    fig_env.tight_layout()

    return {'chemo_t': fig, 'chemo_env': fig_env}


def plot_autocorr_comparison(time, s_mean, correlations, *, windows=None):
    """Plot an attractant overview and labeled ACFs, shading optional time windows."""
    fig, (signal_ax, acf_ax) = plt.subplots(2, 1, figsize=(9, 6), layout='constrained')
    signal_ax.plot(time, s_mean)
    signal_ax.set(xlabel='Time (s)', ylabel='Mean S', title='Population mean attractant', ylim=(0, 1))

    acf_ax.axhline(0, color='0.5', linewidth=0.8)
    for label, (lags, corr) in correlations.items():
        line, = acf_ax.plot(lags, corr, label=label)
        if windows is not None:
            signal_ax.axvspan(*windows[label], color=line.get_color(), alpha=0.2, linewidth=0)
    acf_ax.set(xlabel='Lag (s)', ylabel='Autocorrelation', title='Autocorrelation by time window')
    acf_ax.legend()

    for ax in (signal_ax, acf_ax):
        ax.grid(alpha=0.3)
    return fig


def plot_freq_input(amps, data):
    """Plot frequency, CW fraction, and estimated run and tumble times per cycle."""
    freq = data['f']
    p_tumble = data['p']
    labels = data['labels']
    t_run, t_tumble = helper.get_cycle_times(freq, p_tumble)
    fig, ax = plt.subplots(1, 2, sharex=True, figsize=(11, 5))
    time_ax = ax[1].twinx()
    handles = []
    for idx, label in enumerate(labels):
        line, = ax[0].plot(amps[0], freq[idx], label=label, marker='o')
        color = line.get_color()
        prob, = ax[1].plot(amps[0], p_tumble[idx], 'o-', color=color, label=f'{label} P(tumble)')
        run, = time_ax.plot(amps[0], t_run[idx], 's--', color=color, label=rf'{label} $t_{{run}}$')
        tumble, = time_ax.plot(amps[0], t_tumble[idx], '^:', color=color, label=rf'{label} $t_{{tumble}}$')
        handles.extend([prob, run, tumble])

    ax[0].legend()
    ax[1].legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, -0.16),
                 ncol=3 if len(labels) == 1 else len(labels), frameon=False)
    ax[0].set(xlabel='Input', ylabel='Frequency (Hz)', ylim=(0, max(1, np.ceil(np.max(freq)))))
    ax[1].set(xlabel='Input', ylabel='P(tumble)', ylim=(0, max(0.1, np.ceil(np.max(p_tumble)*10)/10)))
    time_ax.set(ylabel='Time per cycle (s)', ylim=(0, None))

    ax[0].grid(alpha=0.3)
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    return fig


# def plot_frequency_input_curve(m_cfg, t_cfg, noise_i_cfg):
#     """
#     Frequency input curve.
#     Gives a step input of magnitude 0 to 1, increment = 0.1.
#     Input injects to motor. dt obtained from time_config. Output is motor.state[0], measure its oscillation frequency.
#
#     We'll do something funny: have config but only use its noise_sd and noise_type.
#
#     :return: Two figures:
#     1. Output over time, at input=[0.1, 0.5, 1]. Three curves.
#     2. Output oscillation frequency over input. One curve.
#     """
#     t = t_cfg.t
#     unit = t_cfg.unit
#
#     steps, time = helper.get_timestep(t_cfg)
#
#     amp_start = 0
#     amp_stop = 1
#     amp_itv = 0.1
#     amp_steps = int((amp_stop - amp_start) / amp_itv + 1)
#     amps = np.linspace(amp_start, amp_stop, amp_steps)
#
#     m_data = np.zeros((amp_steps, steps))
#     cw_data = np.zeros((amp_steps, steps))
#     ms_data = np.zeros((amp_steps, steps))
#
#     for i in range(amp_steps):
#         noise_sd = noise_i_cfg.noise_sd
#         noise_type = noise_i_cfg.noise_type
#         input_config = configs.InputConfig(start=0, base=0, amp=amps[i], noise_sd=noise_sd,
#                                            noise_type=noise_type)  # TODO: fails for amp=[1,2]
#         m_data[i], cw_data[i], ms_data[i] = run_motor(m_cfg, input_config, t_cfg)
#
#     # Plot a representative subset of the traces.
#     # 1. Plot m(t)
#     plot_indices = (0, 2, 5, 10)
#     fig0, ax0 = plt.subplots(
#         len(plot_indices), 1, sharex=True, figsize=(8, 6)
#     )
#     for ax, idx in zip(ax0, plot_indices):
#         ax.plot(time, m_data[idx])
#         ax.plot(time, ms_data[idx])
#         ax.set(
#             ylabel=r'$V_{m}$',
#             title=f'input={amps[idx]:g}',
#         )
#         ax.grid(alpha=0.3)
#     ax0[-1].set_xlabel(f'time ({unit})')
#     fig0.suptitle('Membrane voltage over time')
#     fig0.tight_layout()
#
#     # 2. Plot cw/ccw(t)
#     fig1, ax1 = plt.subplots(
#         len(plot_indices), 1, sharex=True, figsize=(8, 6)
#     )
#     for ax, idx in zip(ax1, plot_indices):
#         # cw_data = helper.get_cw_data(m_data[idx], m_cfg)
#         ax.plot(time, cw_data[idx])
#         ax.set_yticks([0, 1], labels=['Run', 'Tumble'])
#         ax.set(
#             title=f'input={amps[idx]:g}',
#         )
#         ax.grid(alpha=0.3)
#
#     ax1[-1].set_xlabel(f'time ({unit})')
#     fig1.suptitle('Motor output over time')
#     fig1.tight_layout()

#     return fig0, fig1,


def _plot_s(time, s_data, ax):
    # sample_indices = _one_second_sample_indices(time)
    mean = np.mean(s_data, axis=1)
    sd = np.std(s_data, axis=1)

    # sampled_time = time[sample_indices]
    # sampled_mean = s_mean[sample_indices]
    # sampled_sd = s_sd[sample_indices]

    ax.plot(time, mean, color='tab:blue', label='Mean S')
    ax.fill_between(
        time,
        mean - sd,
        mean + sd,
        color='tab:blue',
        alpha=0.25,
        label='Mean ± SD',
    )
    ax.set(ylabel='S', title='Attractant S(t)')
    ax.grid(alpha=0.3)
    ax.legend()

    return None


def _plot_autocorr(time, s_mean, ax):
    """Plot autocorrelation between now and 1s before. If |r| resembles memory/same trend as 1 s ago
    TODO: this is autocorr of a fixed lag over time window., """
    # Assume time is 0, 0.1, 0.2, ... in s.
    tau = 10  # t_shift
    w = 20  # time window
    half_w = int(w / 2)

    r = np.full(s_mean.shape, np.nan)

    for i in range(half_w + tau, s_mean.shape[0] - half_w):
        X = s_mean[i - half_w - tau: i + half_w - tau]
        Y = s_mean[i - half_w: i + half_w]

        r[i] = corr(X, Y)

    # Plot corr
    ax.plot(time, r)
    ax.set(ylabel='R', title='Autocorrelation R(t)')
    ax.grid(alpha=0.3)
    ax.legend()


def _plot_cw(time, cw_data, ax):
    if cw_data.shape[1] == 1:
        ax.step(time, cw_data[:, 0], where='post', color='tab:orange')
    else:
        sample_indices = _one_second_sample_indices(time)
        tumble_probability = np.mean(cw_data, axis=1)
        ax.plot(time[sample_indices], tumble_probability[sample_indices], color='tab:orange')
    ax.set(
        xlabel='time (s)',
        ylabel='P(tumble)',
        title='Tumble probability',
        ylim=(-0.05, 1.05),
        label='Mean P(tumble)'
    )
    ax.grid(alpha=0.3)


def corr(X, Y):
    if np.ptp(X) == 0 or np.ptp(Y) == 0:
        return np.nan
    return None
