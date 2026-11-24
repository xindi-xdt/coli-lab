import json
import shutil
import subprocess

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as stats
import seaborn as sns

if __package__:
    from . import bacterium, configs, environment, helper, interface, motor
else:
    import sys
    from pathlib import Path

    project_root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(project_root))
    from utils import (
        bacterium,
        configs,
        environment,
        helper,
        interface,
        motor,
    )


def plot_phase_diagram(m_cfg=None, t_cfg=None, input_current=1.0):
    """Plot the FHN phase plane and stable orbit at a constant input."""
    if m_cfg is None:
        m_cfg = fn_motor_config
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


def _count_completed_tumbles(cw_trace):
    """Count complete run -> tumble -> run cycles in a motor trace."""
    tumble_started = False
    event_count = 0

    for previous_state, current_state in zip(cw_trace[:-1], cw_trace[1:]):
        if not previous_state and current_state:
            tumble_started = True
        elif previous_state and not current_state and tumble_started:
            event_count += 1
            tumble_started = False

    return event_count


def run_motor(m_cfg, i_cfg, t_cfg):
    """
    :param m_cfg:
    :param i_cfg:
    :param t_cfg:
    :return: v_data, cw_data, vs_data
    """
    # Assemble cfg to obj
    steps = helper.get_step(t_cfg)
    arr_input = helper.get_input(i_cfg, t_cfg)

    m = motor.assemble_motor(m_cfg, t_cfg, arr_input[0])
    # Run obj
    # return run_m(arr_input, m, steps)
    v_data = np.zeros(steps, )
    cw_data = np.zeros(steps, )
    vs_data = None
    if isinstance(m, motor.LeakyIntegrateFireMotor):
        vs_data = np.zeros(steps, )
        for i in range(steps):
            m.step(arr_input[i])
            v_data[i] = m.get_v()[0]
            cw_data[i] = m.get_cw()[0]
            vs_data[i] = m.get_vs()[0]
    elif isinstance(m, motor.FitzhughNagumoMotor):
        for i in range(steps):
            m.step(arr_input[i])
            v_data[i] = m.get_v()[0]
            cw_data[i] = m.get_cw()[0]

    return v_data, cw_data, vs_data


def run_bacteria(b_cfg, m_cfg, t_cfg, i_cfg):
    """
    :param b_cfg:
    :param m_cfg:
    :param t_cfg:
    :param i_cfg: noise to S, not motor input I
    :return: v_data, cw_data, vs_data
    """
    steps = helper.get_step(t_cfg)

    k_data = np.zeros(steps, )
    i_data = np.zeros(steps, )
    m_data = np.zeros(steps, )
    b = bacterium.Bacterium(b_cfg, m_cfg, t_cfg)

    arr_input = helper.get_input(i_cfg, t_cfg)
    b._initialize(arr_input[0])

    for i in range(steps):
        b.step(arr_input[i])

        k_data[i] = b.get_k()
        i_data[i] = b.get_i()
        m_data[i] = b.get_m()

    return arr_input, k_data, i_data, m_data


def run_inputs(m_cfg, t_cfg, noise_i_cfg):
    """
    Frequency input curve.
    Gives a step input of magnitude 0 to 1, increment = 0.1.
    Input injects to motor. dt obtained from time_config. Output is motor.state[0], measure its oscillation frequency.

    We'll do something funny: have config but only use its noise_sd and noise_type.

    :return: Two figures:
    1. Output over time, at input=[0.1, 0.5, 1]. Three curves.
    2. Output oscillation frequency over input. One curve.
    """
    t = t_cfg.t
    steps, time = helper.get_timestep(t_cfg)

    amp_start = 0
    amp_stop = 1
    amp_itv = 0.1
    amp_steps = int((amp_stop - amp_start) / amp_itv + 1)
    amps = np.linspace(amp_start, amp_stop, amp_steps)

    m_data = np.zeros((amp_steps, steps))
    cw_data = np.zeros((amp_steps, steps))
    ms_data = np.zeros((amp_steps, steps))

    for i in range(amp_steps):
        noise_sd = noise_i_cfg.noise_sd
        noise_type = noise_i_cfg.noise_type
        input_config = configs.InputConfig(start=0.1, base=0, amp=amps[i], noise_sd=noise_sd,
                                           noise_type=noise_type)  # TODO: fails for amp=[1,2]
        m_data[i], cw_data[i], ms_data[i] = run_motor(m_cfg, input_config, t_cfg)

    # 3. Plot Frequency = count / time
    freq = np.zeros(amp_steps)
    for i in range(amp_steps):
        freq[i] = _count_completed_tumbles(cw_data[i])

    freq = freq / t  # Only supports unit = s

    cw_bias = helper.get_cw_bias(cw_data, over='t')

    return amps, freq, cw_bias


def run_chemotaxis(b_cfg, m_cfg, e_cfg, t_cfg, if_cfg):
    """Run one bacterium and return the environment and recorded signals."""
    steps, time = helper.get_timestep(t_cfg)
    env = environment.build_env(e_cfg)

    p_cfg = configs.PopulationConfig(n=1)

    simulation = interface.EnvBacInterface(
        env=env, b_cfg=b_cfg, if_cfg=if_cfg, m_cfg=m_cfg, t_cfg=t_cfg, p_cfg=p_cfg
    )
    s_data = np.zeros((steps, 1))
    k_data = np.zeros((steps, 1))
    i_data = np.zeros((steps, 1))
    m_data = np.zeros((steps, 1))
    c_data = np.zeros((steps, 2, 1))
    cw_data = np.zeros((steps, 1), dtype=bool)

    for step in range(steps):
        s_data[step], c_data[step] = simulation.step()
        k_data[step] = simulation.agent.get_k()
        i_data[step] = simulation.agent.get_i()
        m_data[step] = simulation.agent.get_m()
        cw_data[step] = simulation.agent.get_cw()

    return time, env, s_data, m_data, c_data, cw_data, k_data, i_data


def run_pop_response(p_cfg, b_cfg, m_cfg, t_cfg, i_cfg_bac, i_cfg_motor):
    """
    :param p_cfg:
    :param b_cfg:
    :param m_cfg:
    :param t_cfg:
    :param i_cfg_bac:
    :param i_cfg_motor:
    :return: v_data, cw_data, vs_data
    """
    np.random.seed(0)

    steps, time = helper.get_timestep(t_cfg)

    # Run bacteria shell
    s_data, _, i_data, _ = run_bacteria(b_cfg, None, t_cfg, i_cfg_bac)

    n = p_cfg.n
    gain = 1
    arr_a_array = np.tile(i_data * gain, (n, 1))
    # Noise
    # arr_a_array = np.tile(i_data, (n, 1))
    for i in range(n):
        arr_a_array[i] += helper.get_color_noise(i_cfg_motor, t_cfg)

    # Empty
    m_cw_data = np.zeros((n, steps))

    # Do this to 100 cells.
    for i in range(n):
        m = motor.assemble_motor(m_cfg, t_cfg)  # TODO: make n matrix calc.
        for j in range(steps):
            i_input = arr_a_array[i, j]
            m.step(i_input)
            m_cw_data[i, j] = m.get_cw()

    cw_bias_data = np.sum(m_cw_data, axis=0) / n

    fig, ax = plt.subplots(
        2, 1, sharex=True, figsize=(8, 6)
    )
    ax[0].plot(time, s_data)
    ax[0].set_ylabel('S')
    ax[1].plot(time, cw_bias_data)
    ax[1].set(
        xlabel=f'time ({t_cfg.unit})',
        ylabel='CW bias',
        ylim=(-0.05, 1.05),
    )
    for response_axis in ax:
        response_axis.grid(alpha=0.3)

    fig.suptitle('Population response')
    fig.tight_layout()

    return fig


def run_pop_chemotaxis(p_cfg, b_cfg, m_cfg, e_cfg, t_cfg, if_cfg):
    """

    :param p_cfg:
    :param b_cfg:
    :param m_cfg:
    :param e_cfg:
    :param t_cfg:
    :param if_cfg:
    :return: time, env, data
    """
    np.random.seed(0)
    steps, time = helper.get_timestep(t_cfg)
    env = environment.build_env(e_cfg)
    N = p_cfg.n

    simulation = interface.EnvBacInterface(
        env=env, b_cfg=b_cfg, if_cfg=if_cfg, m_cfg=m_cfg, t_cfg=t_cfg, p_cfg=p_cfg
    )
    s_data = np.zeros((steps, N))
    # k_data = np.zeros((steps, N))
    # i_data = np.zeros((steps, N))
    # m_data = np.zeros((steps, N))
    c_data = np.zeros((steps, 2, N))
    cw_data = np.zeros((steps, N), dtype=bool)

    for i in range(steps):
        s_data[i], c_data[i] = simulation.step()
        # k_data[i] = simulation.agent.get_k()
        # i_data[i] = simulation.agent.get_i()
        # m_data[i] = simulation.agent.get_m()
        cw_data[i] = simulation.agent.get_cw()

    data = {'s': s_data, 'c': c_data, 'cw': cw_data}

    return time, env, data


def plot_pop_chemotaxis(time, env, data):
    # TODO: 1. When number of bacteria > 5, do not
    fig, ax = plt.subplots(2, 1, sharex=True, figsize=(10, 6))

    _plot_s(time, data['s'], ax[0])
    _plot_cw(time, data['cw'], ax[1])
    fig.suptitle(f'Population chemotaxis (n={data["s"].shape[1]})')
    fig.tight_layout()

    fig_env, ax_env = plt.subplots(figsize=(6, 5))
    _plot_env(env, data['c'], ax_env, time=time)
    fig_env.tight_layout()

    return fig, fig_env


def _one_second_sample_indices(time):
    """Return indices nearest to one-second intervals in a time array."""
    time = np.asarray(time)
    if time.ndim != 1:
        raise ValueError('time must be a one-dimensional array.')
    if time.size < 2:
        return np.arange(time.size)
    if np.any(np.diff(time) <= 0):
        raise ValueError('time must be strictly increasing.')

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


def _plot_s(time, s_data, ax):
    sample_indices = _one_second_sample_indices(time)
    s_mean = np.mean(s_data, axis=1)
    s_sd = np.std(s_data, axis=1)

    sampled_time = time[sample_indices]
    sampled_mean = s_mean[sample_indices]
    sampled_sd = s_sd[sample_indices]

    ax.plot(sampled_time, sampled_mean, color='tab:blue', label='Mean S')
    ax.fill_between(
        sampled_time,
        sampled_mean - sampled_sd,
        sampled_mean + sampled_sd,
        color='tab:blue',
        alpha=0.25,
        label='Mean ± SD',
    )
    ax.set(ylabel='S', title='Attractant S(t)')
    ax.grid(alpha=0.3)
    ax.legend()


def _plot_cw(time, cw_data, ax):
    sample_indices = _one_second_sample_indices(time)
    tumble_probability = np.mean(cw_data, axis=1)

    ax.plot(
        time[sample_indices],
        tumble_probability[sample_indices],
        color='tab:orange',
    )
    ax.set(
        xlabel='time (s)',
        ylabel='P(tumble)',
        title='Tumble probability P(tumble, t)',
        ylim=(-0.05, 1.05),
    )
    ax.grid(alpha=0.3)


def _plot_env(env, c_data, ax_env, time=None):
    """
    :param env:
    :param c_data:
    :param ax_env:
    :param time:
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


    # env_r = e_cfg.r
    # axis_values = np.linspace(-env_r, env_r, 201)
    # x_grid, y_grid = np.meshgrid(axis_values, axis_values)
    # radial_distance = np.hypot(x_grid, y_grid)
    # inside_dish = radial_distance <= env_r
    # env_conc = np.full(radial_distance.shape, np.nan)
    # if isinstance(e_cfg, (environment.Quadratic, environment.Saddle)):
    #     env_conc[inside_dish] = e_cfg.get_s(
    #         x_grid[inside_dish],
    #         y_grid[inside_dish],
    #     )
    # else:
    #     env_conc[inside_dish] = np.fromiter(
    #         (e_cfg.get_s(rho) for rho in radial_distance[inside_dish]),
    #         dtype=float,
    #         count=np.count_nonzero(inside_dish),
    #     )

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

    c_data = np.asarray(c_data)
    if c_data.ndim == 2:
        c_data = c_data[:, :, np.newaxis]
    sample_indices = (
        _one_second_sample_indices(time)
        if time is not None
        else np.arange(c_data.shape[0])
    )
    sampled_coordinates = c_data[sample_indices]

    N = c_data.shape[2]
    if N <= 5:
        for bacterium_index in range(N):
            trajectory = sampled_coordinates[:, :, bacterium_index]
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
    ax_env.set(
        xlabel='x (μm)',
        ylabel='y (μm)',
        title='Trajectories through env_conc field',
        xlim=(-env_r, env_r),
        ylim=(-env_r, env_r),
        aspect='equal',
    )
    ax_env.legend(loc='best')
    ax_env.figure.colorbar(field, ax=ax_env, label='S')

def _plot_trace(env, trace_data, ax_env, time=None):
    pass

def frequency_input_curve(m_cfg, t_cfg, noise_i_cfg):
    """
    Frequency input curve.
    Gives a step input of magnitude 0 to 1, increment = 0.1.
    Input injects to motor. dt obtained from time_config. Output is motor.state[0], measure its oscillation frequency.

    We'll do something funny: have config but only use its noise_sd and noise_type.

    :return: Two figures:
    1. Output over time, at input=[0.1, 0.5, 1]. Three curves.
    2. Output oscillation frequency over input. One curve.
    """
    t = t_cfg.t
    unit = t_cfg.unit

    steps, time = helper.get_timestep(t_cfg)

    amp_start = 0
    amp_stop = 1
    amp_itv = 0.1
    amp_steps = int((amp_stop - amp_start) / amp_itv + 1)
    amps = np.linspace(amp_start, amp_stop, amp_steps)

    m_data = np.zeros((amp_steps, steps))
    cw_data = np.zeros((amp_steps, steps))
    ms_data = np.zeros((amp_steps, steps))

    for i in range(amp_steps):
        noise_sd = noise_i_cfg.noise_sd
        noise_type = noise_i_cfg.noise_type
        input_config = configs.InputConfig(start=0, base=0, amp=amps[i], noise_sd=noise_sd,
                                           noise_type=noise_type)  # TODO: fails for amp=[1,2]
        m_data[i], cw_data[i], ms_data[i] = run_motor(m_cfg, input_config, t_cfg)

    # Plot a representative subset of the traces.
    # 1. Plot m(t)
    plot_indices = (0, 2, 5, 10)
    fig0, ax0 = plt.subplots(
        len(plot_indices), 1, sharex=True, figsize=(8, 6)
    )
    for ax, idx in zip(ax0, plot_indices):
        ax.plot(time, m_data[idx])
        ax.plot(time, ms_data[idx])
        ax.set(
            ylabel=r'$V_{m}$',
            title=f'input={amps[idx]:g}',
        )
        ax.grid(alpha=0.3)
    ax0[-1].set_xlabel(f'time ({unit})')
    fig0.suptitle('Membrane voltage over time')
    fig0.tight_layout()

    # 2. Plot cw/ccw(t)
    fig1, ax1 = plt.subplots(
        len(plot_indices), 1, sharex=True, figsize=(8, 6)
    )
    for ax, idx in zip(ax1, plot_indices):
        # cw_data = helper.get_cw_data(m_data[idx], m_cfg)
        ax.plot(time, cw_data[idx])
        ax.set_yticks([0, 1], labels=['Run', 'Tumble'])
        ax.set(
            title=f'input={amps[idx]:g}',
        )
        ax.grid(alpha=0.3)

    ax1[-1].set_xlabel(f'time ({unit})')
    fig1.suptitle('Motor output over time')
    fig1.tight_layout()

    # 3. Plot Frequency = count / time
    freq = np.zeros(amp_steps)
    for i in range(amp_steps):
        freq[i] = _count_completed_tumbles(cw_data[i])
    t_sec = None
    if unit == 's':
        t_sec = t
    elif unit == 'ms':
        t_sec = t / 1000
    freq = freq / t_sec

    fig2, ax2 = plt.subplots()
    ax2.plot(amps, freq, marker='o')
    ax2.set(
        xlabel='input',
        ylabel='Hz',
        title='Tumble frequency',
    )
    # ax2.set_xticks(input_ticks)
    ax2.grid(alpha=0.3)
    fig2.tight_layout()

    cw_bias = helper.get_cw_bias(cw_data, over='t')

    fig3, ax3 = plt.subplots()
    ax3.plot(amps, cw_bias, marker='o')
    ax3.set(
        xlabel='input',
        ylabel='P(tumble)',
        title='Tumble probability',
        ylim=(-0.05, 1.05),
    )
    # ax3.set_xticks(input_ticks2)
    ax3.grid(alpha=0.3)
    fig3.tight_layout()

    return fig0, fig1, fig2, fig3


def bcw_input_curve(m_cfg, t_cfg, i_cfg):
    """
    Bias(CW) over n motors. Input is a step/pulse current with noise.

    :param m_cfg:
    :param t_cfg:

    Range: amp [0, 2.4] (bias=[0.9, 0.1] at noise_sd=0.2), interval [0.05, 0.5] (smoothing)

    If step starts at 0.1s, randomizing v0 and w0 is useless, because it gets forgotten quickly.
    TODO: consider step start=0
    :return:
    """
    # Make the noise sequence reproducible across calls to this analysis.
    np.random.seed(0)

    n = 20
    dt = t_cfg.dt
    unit = t_cfg.unit

    steps, time = helper.get_timestep(t_cfg)

    i_data = np.zeros((2, steps))
    m_data = np.zeros((n, steps))

    # Plot first two input (same base, different noise).
    for j in range(n):
        if j < 2:
            i_data[j] = helper.get_input(i_cfg, t_cfg)
        m_data[j] = run_motor(m_cfg, i_cfg, t_cfg)

    # Sample every 0.05 seconds and calculate the fraction of motors in CCW.
    interval = 0.05 if unit == 's' else 50  # smooths out fast oscillation [0.05 and 0.5]
    interval_steps = max(1, round(interval / dt))
    idx_sample = np.arange(0, steps, interval_steps)

    cw_bias = helper.get_cw_bias(m_data, m_cfg, over='n')

    fig, ax = plt.subplots(2, 1)
    for i in range(2):
        ax[0].plot(time, i_data[i], label=f'input to n{i + 1}')
    ax[0].set_title(f'Input (2 out of {n} inputs)')

    ax[1].plot(time[idx_sample], cw_bias[idx_sample])
    ax[1].set(
        xlabel=f'time ({unit})',
        ylabel='CW bias',
        title=f'CW bias (n={n})',
        ylim=(-0.05, 1.05),
    )
    ax[1].grid(alpha=0.3)
    fig.tight_layout()

    return fig


def input_response(bac_config, motor_config, time_config, input_config):
    s_data, k_data, a_data, m_data = run_bacteria(bac_config, motor_config, time_config, input_config)

    _, time = helper.get_timestep(time_config)
    response_data = (s_data, k_data, a_data, m_data)
    response_labels = ('s', 'k', 'i', 'm')

    fig, ax = plt.subplots(
        4, 1, sharex=True, figsize=(8, 8)
    )
    for response_axis, values, label in zip(
            ax, response_data, response_labels
    ):
        response_axis.plot(time, values)
        response_axis.set_ylabel(label)
        response_axis.grid(alpha=0.3)

    ax[-1].set_xlabel(f'time ({time_config.unit})')
    fig.suptitle('Impulse response')
    fig.tight_layout()

    return fig


### Population


def pop_pulse_response(b_cfg, m_cfg):
    """
    b_input: input to bacteria (external stimulus): no noise
    m_input: input to motor: noisy
    :param m_cfg: motor config
    :return:
    """
    amp = 1  # or 0.1
    # amp = 0.1
    b_input_cfg = configs.InputConfig(start=10, base=0.5, amp=amp, end=10.1, noise_sd=0.0, noise_type=None)
    m_input_cfg = configs.InputConfig(start=0, base=0, amp=0, end=-1, noise_sd=0.1, noise_type='color')
    pop_cfg = configs.PopulationConfig(n=50)
    t_cfg = configs.TimeConfig(t=20, dt=0.001, unit='s')

    return run_pop_response(pop_cfg, b_cfg, m_cfg, t_cfg, b_input_cfg, m_input_cfg)


def pop_step_response(b_cfg, m_cfg):
    amp = 1
    b_input_cfg = configs.InputConfig(start=10, base=0.5, amp=amp, end=-1, noise_sd=0.0, noise_type=None)
    m_input_cfg = configs.InputConfig(start=0, base=0, amp=0, end=-1, noise_sd=0.1, noise_type='color')
    pop_cfg = configs.PopulationConfig(n=50)
    t_cfg = configs.TimeConfig(t=20, dt=0.001, unit='s')
    return run_pop_response(pop_cfg, b_cfg, m_cfg, t_cfg, b_input_cfg, m_input_cfg)


def chemotaxis(b_cfg, m_cfg, e_cfg, t_cfg, if_cfg):
    """
    This version is noise-free. Env doesn't have noise.
    :param b_cfg: bacteria
    :param m_cfg: motor
    :param e_cfg: environment
    :param t_cfg: time
    :param if_cfg: interface
    :return: fig_2d (2d playground) , fig_skim (S, K, I, M)
    """
    np.random.seed(0)
    time, e, s_data, m_data, c_data, cw_data, k_data, i_data = run_chemotaxis(
        b_cfg, m_cfg, e_cfg, t_cfg, if_cfg
    )

    fig_2d, ax_2d = plt.subplots(1, 1, sharex=True, figsize=(7, 6))
    env_r = e.r
    axis_values = np.linspace(-env_r, env_r, int(env_r * 2 + 1))
    x_grid, y_grid = np.meshgrid(axis_values, axis_values)
    xy_grid = np.stack((x_grid, y_grid), axis=0)
    in_dish = np.hypot(x_grid, y_grid) <= env_r
    env_conc = np.full(x_grid.shape, np.nan)
    env_conc_square = e.get_s(xy_grid)
    env_conc[in_dish] = env_conc_square[in_dish]

    _plot_env(e, env_conc, ax_2d, )

    field = ax_2d.pcolormesh(
        x_grid, y_grid, env_conc, shading='auto', cmap='viridis'
    )
    # Plots a circle
    dish_boundary = plt.Circle(
        (0, 0), env_r, fill=False, color='black', linewidth=1.5
    )
    ax_2d.add_patch(dish_boundary)
    ax_2d.plot(
        c_data[:, 0], c_data[:, 1], color='white', linewidth=1.2,
        label='trajectory',
    )
    ax_2d.scatter(
        *c_data[0], color='tab:green', s=40, zorder=3, label='start'
    )
    ax_2d.scatter(
        *c_data[-1], color='tab:red', s=40, zorder=3, label='end'
    )
    ax_2d.set(
        xlabel='x (μm)',
        ylabel='y (μm)',
        title='Trajectory through env_conc field',
        xlim=(-env_r, env_r),
        ylim=(-env_r, env_r),
        aspect='equal',
    )
    ax_2d.legend(loc='best')
    fig_2d.colorbar(field, ax=ax_2d, label='S')

    fig_2d.suptitle('Chemotaxis response')

    fig_skim, ax_skim = plt.subplots(4, 1, sharex=True, figsize=(12, 9))

    ax_skim[0].plot(time, s_data)
    ax_skim[0].set(
        xlabel=f'time ({t_cfg.unit})',
        ylabel='S',
        title='Attractant S(t)',
    )
    ax_skim[0].grid(alpha=0.3)
    ax_skim[1].plot(time, k_data)
    ax_skim[1].set(ylabel='K', title='Bacteria kinetics K(t)')
    ax_skim[2].plot(time, i_data)
    ax_skim[2].set(ylabel='I', title='Input to motor I(t)')
    ax_skim[3].plot(time, cw_data)
    ax_skim[3].set(xlabel=f'time ({t_cfg.unit})', title='Motor state')
    ax_skim[3].set_yticks([0, 1], labels=['run', 'tumble'])
    fig_skim.tight_layout()

    return fig_2d, fig_skim


def pop_chemotaxis(b_cfg, m_cfg, e_cfg, t_cfg):
    """"""
    np.random.seed(0)

    n = 50
    if_cfg = configs.InterfaceConfig(random=True, angle_deg_per_s=1000, speed_um_per_s=25)

    steps, time = helper.get_timestep(t_cfg)

    # Run/tumble
    s_data = np.zeros((n, steps))
    # m_data = np.zeros(steps)
    # c_data = np.zeros((steps, 2))  # coordinate
    cw_data = np.zeros((n, steps))

    for i in range(n):
        # Initialize random position
        b = bacterium.Bacterium(b_cfg, m_cfg, t_cfg)
        e = environment.Environment(e_cfg)
        sim = interface.EnvBacInterface(env=e, agent=b, if_cfg=if_cfg)
        for j in range(steps):
            s_data[i, j], _ = sim.step()
            # m_data[i] = sim.agent.get_m()
            cw_data[i, j] = sim.agent.motor.get_cw()

    fig, ax = plt.subplots(2, 1, figsize=(12, 12))

    ## 95% confidence interval = 1.96 SD
    s_mean = np.mean(s_data, axis=0)
    s_sem = np.std(s_data, axis=0, ddof=1) / np.sqrt(n)  # dof = N - ddof
    s_ci_95 = 1.96 * s_sem

    ax[0].plot(time, s_mean, label='Mean S', color='tab:blue')
    ax[0].fill_between(
        time,
        s_mean - s_ci_95,
        s_mean + s_ci_95,
        alpha=0.25,
        label='95% CI',
        color='tab:blue'
    )
    ax[0].set(
        ylabel='S',
        title='Attractant S(t)',
    )
    ax[0].legend()
    ax[0].grid(alpha=0.3)

    ax[1].plot(time, np.mean(cw_data, axis=0))
    ax[1].set(
        ylabel='P(tumble)',
        title='Tumble probability P(tumble, t)',
    )
    ax[1].grid(alpha=0.3)
    ax[-1].set(xlabel=f'time ({t_cfg.unit})')

    fig.suptitle(f'n={n} Population chemotaxis')

    return fig


### Demo
lif_motor_config = configs.FixedLIF(k=7, threshold=1, dur_fire=0.15, reset=-1)
fn_motor_config = configs.FitzhughNagumo(tau_v=0.0025, tau_w=0.25, m=2.7373053, k=12,
                                         w0=0.09100281)


def demo_phase():
    motor_config = fn_motor_config
    for ic in [0.5, 1]:
        time_config = configs.TimeConfig(t=20, dt=0.001, unit='s')
        fig = plot_phase_diagram(motor_config, time_config, input_current=ic)
        fig.show()


def demo_freq_input_fn():
    np.random.seed(0)
    motor_config = fn_motor_config
    time_config = configs.TimeConfig(t=10, dt=0.001, unit='s')
    # Colored noise
    input_cfg = configs.InputConfig(start=0, base=0, amp=0, end=0, noise_sd=0.,
                                    noise_type=None)  # TODO: noise_sd=0.1 to 0.2
    # White noise
    # input_cfg = configs.InputConfig(start=0, base=0, amp=0, end=0, noise_sd=0.005, noise_type='white')
    fig0, fig1, fig2, fig3 = frequency_input_curve(motor_config, time_config, input_cfg)
    fig0.show()
    fig1.show()
    fig2.show()
    fig3.show()


def demo_freq_input_lif():
    m_cfg = lif_motor_config
    t_cfg = configs.TimeConfig(t=10, dt=0.001, unit='s')
    # Colored noise
    i_cfg = configs.InputConfig(start=0, base=0, amp=0, end=0, noise_sd=0.2,
                                noise_type='color')  # TODO: noise_sd=0.1 to 0.2
    # White noise
    # input_cfg = configs.InputConfig(start=0, base=0, amp=0, end=0, noise_sd=0.005, noise_type='white')
    fig0, fig1, fig2, fig3 = frequency_input_curve(m_cfg, t_cfg, i_cfg)
    fig0.show()
    fig1.show()
    fig2.show()
    fig3.show()


def demo_bcw_fn():
    time_config = configs.TimeConfig(t=20, dt=0.001, unit='s')
    input_config = configs.InputConfig(start=0, base=0, amp=1.2, noise_sd=0.1, noise_type='color')
    fig1 = bcw_input_curve(fn_motor_config, time_config, input_config)
    fig1.show()


def demo_bcw_lif():
    time_config = configs.TimeConfig(t=20, dt=0.001, unit='s')
    input_config = configs.InputConfig(start=0, base=0, amp=1.2, noise_sd=0.1, noise_type='color')

    fig1 = bcw_input_curve(lif_motor_config, time_config, input_config)
    fig1.show()


# Population response
def demo_pop_lif():
    m_cfg = lif_motor_config
    pop_pulse_fig = pop_pulse_response(m_cfg)
    pop_step_fig = pop_step_response(m_cfg)
    pop_pulse_fig.show()
    pop_step_fig.show()


def demo_pop_fn():
    m_cfg = fn_motor_config
    pop_pulse_fig = pop_pulse_response(m_cfg)
    pop_step_fig = pop_step_response(m_cfg)
    pop_pulse_fig.show()
    pop_step_fig.show()


# TODO: try

### Chemotaxis

def demo_chemo_fn():
    time_config = configs.TimeConfig(t=60, dt=0.001, unit='s')
    if_config = configs.InterfaceConfig(random=False, speed_um_per_s=10, angle_deg_per_s=1000)  # TODO: speed_um_per_s
    bacteria_config = configs.BacteriaConfig(S_st=0.5, a_st=0.5)
    env_config = configs.EnvironmentConfig(r_um=100, s_max=1)

    chemo_fig0, fig = chemotaxis(bacteria_config, fn_motor_config, env_config, time_config, if_config)
    chemo_fig0.show()
    fig.show()


def demo_chemo_lif():
    motor_config = lif_motor_config
    time_config = configs.TimeConfig(t=60, dt=0.001, unit='s')
    bacteria_config = configs.BacteriaConfig(S_st=0.5, a_st=0.5)
    env_config = configs.EnvironmentConfig(r_um=150, s_max=1)
    if_config = configs.InterfaceConfig(random=False, speed_um_per_s=25, angle_deg_per_s=1000)
    chemo_fig0, fig = chemotaxis(bacteria_config, motor_config, env_config, time_config, if_config)
    chemo_fig0.show()
    fig.show()


def demo_pop_chemo(motor_config):
    for i in [50]:
        time_config = configs.TimeConfig(t=60, dt=0.001, unit='s')
        bacteria_config = configs.BacteriaConfig(S_st=0.5, a_st=0.5)
        env_config = configs.EnvironmentConfig(r_um=i, s_max=1)
        chemo_fig = pop_chemotaxis(bacteria_config, motor_config, env_config, time_config)
        chemo_fig.show()


def demo_pop_chemo_fn():
    demo_pop_chemo(fn_motor_config)


def demo_pop_chemo_lif():
    demo_pop_chemo(lif_motor_config)


def video_chemo(r, motor_type):
    """
    Use pixiJS to produce a video of a single bacteria performing chemotaxis. Show three plots in a rectangular frame:
    (1) On the left, a 2D graph of the environment, with concentration denoted in shade, show radius in um.
    (2) On the right, two rows: (i) Row 1 plots stimulus sensed by the bacteria over time; (ii) Row 2 plots bacteria's self.motor.get_cw(), where True=Tumble, False=Run.
    Create function chemotaxis() for running, and use data arrays c_data, s_data cw_data.
    Clean, organized code.
    Store pixijs relevant code in folder ./pixijs
    Store video in ./artifacts
    """
    time_config = configs.TimeConfig(t=60, dt=0.001, unit='s')
    bacteria_config = configs.BacteriaConfig(S_st=0.5, a_st=0.5)
    env_config = configs.EnvironmentConfig(r_um=r, s_max=1)
    if_config = configs.InterfaceConfig(random=False, speed_um_per_s=25, angle_deg_per_s=1000)

    motor_config = lif_motor_config if motor_type == 'lif' else fn_motor_config
    time, env, s_data, _, c_data, cw_data, k_data, i_data = run_chemotaxis(
        bacteria_config,
        motor_config,
        env_config,
        time_config,
        if_config,
    )

    project_root = Path(__file__).resolve().parents[3]
    pixi_dir = project_root / 'pixijs'
    artifact_dir = project_root / 'artifacts'
    data_path = pixi_dir / 'chemotaxis_data.json'
    renderer_path = pixi_dir / 'render_video.mjs'
    output_path = artifact_dir / f'{motor_type}_r={r}_chemotaxis.mp4'

    if not renderer_path.is_file():
        raise FileNotFoundError(
            f'PixiJS renderer not found: {renderer_path}'
        )

    npm = shutil.which('npm')
    ffmpeg = shutil.which('ffmpeg')
    if npm is None or ffmpeg is None:
        missing = ', '.join(
            name for name, executable in (('npm', npm), ('ffmpeg', ffmpeg))
            if executable is None
        )
        raise RuntimeError(
            f'Cannot render the chemotaxis video; missing: {missing}.'
        )

    pixi_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir.mkdir(parents=True, exist_ok=True)

    # The environment is radially symmetric, so a compact radial profile is
    # sufficient for PixiJS to reconstruct its concentration shading.
    radii = np.linspace(0.0, env.r, 256)
    concentration = [float(env.get_s(radius)) for radius in radii]
    payload = {
        'time': np.asarray(time, dtype=float).tolist(),
        'coordinates': np.asarray(c_data, dtype=float).tolist(),
        'stimulus': np.asarray(s_data, dtype=float).tolist(),
        'tumble': np.asarray(cw_data, dtype=bool).tolist(),
        'environment': {
            'radiusUm': float(env.r),
            'radiiUm': radii.tolist(),
            'concentration': concentration,
        },
        'video': {
            'fps': 30,
            'width': 1280,
            'height': 720,
        },
    }
    data_path.write_text(json.dumps(payload, separators=(',', ':')))

    dependencies = (
        pixi_dir / 'node_modules' / 'pixi.js',
        pixi_dir / 'node_modules' / 'puppeteer',
    )
    if not all(dependency.is_dir() for dependency in dependencies):
        try:
            subprocess.run(
                [npm, 'install', '--no-audit', '--no-fund'],
                cwd=pixi_dir,
                check=True,
            )
        except subprocess.CalledProcessError as error:
            raise RuntimeError(
                'Failed to install the PixiJS video renderer dependencies.'
            ) from error

    try:
        subprocess.run(
            [
                npm,
                'run',
                'render',
                '--',
                str(data_path),
                str(output_path),
                ffmpeg,
            ],
            cwd=pixi_dir,
            check=True,
        )
    except subprocess.CalledProcessError as error:
        raise RuntimeError('Failed to render the chemotaxis video.') from error

    if not output_path.is_file():
        raise RuntimeError(f'Video renderer did not create {output_path}.')

    return output_path


if __name__ == '__main__':
    ### Phase diagram
    # demo_phase()

    ### CW bias curve
    # demo_bcw_fn()
    # demo_bcw_lif()

    ### Frequency input curve
    # demo_freq_input_lif()
    # demo_freq_input_fn()

    # Single response
    # single_cell_input_response()

    ## Population response
    # demo_pop_fn()
    # demo_pop_lif()

    ### Chemotaxis
    demo_chemo_fn()
    # demo_chemo_lif()

    # video_path = video_chemo_fn()
    # print(f'Saved chemotaxis video to {video_path}')
    # video_chemo(r=150, motor_type='fn')
    # demo_pop_chemo_fn()
    # demo_pop_chemo_lif()


def test_paired_samples_t(s0, s_end):
    N = s0.shape[0]
    df = pd.DataFrame({
        'run_id': range(1, N + 1),
        'signal_t0': s0,
        'signal_t200': s_end
    })

    df['difference'] = df['signal_t200'] - df['signal_t0']

    # --- STEP 1: Statistical Test for Normality (Shapiro-Wilk) ---
    # H0: The data is normally distributed.
    # Ha: The data is NOT normally distributed.
    shapiro_stat, shapiro_p_value = stats.shapiro(df['difference'])

    print(f"Shapiro-Wilk Test:")
    print(f"Statistic = {shapiro_stat:.4f}, p-value = {shapiro_p_value:.4f}")

    if shapiro_p_value > 0.05:
        print("-> Result: Fail to reject H0. The differences appear normal. Use Paired t-test.\n")
        t_stat, p_val_t = stats.ttest_rel(df['signal_t200'], df['signal_t0'])
        print(f"\n--- Paired t-test ---")
        print(f"t-statistic: {t_stat:.4f}")
        print(f"p-value:     {p_val_t:.4e}")
    else:
        print("-> Result: Reject H0. The differences are NOT normal. Use Wilcoxon Signed-Rank test.\n")
        wilcoxon_stat, p_val_w = stats.wilcoxon(df['signal_t200'], df['signal_t0'])
        print(f"\n--- Wilcoxon Signed-Rank Test ---")
        print(f"statistic:   {wilcoxon_stat:.4f}")
        print(f"p-value:     {p_val_w:.4e}")

    # --- STEP 2: Visual Check (Q-Q Plot) ---
    # Visual inspection is crucial to see *how* it deviates from normality.
    plt.figure()
    stats.probplot(df['difference'], dist="norm", plot=plt)
    plt.title("Q-Q Plot of Differences (t=200 vs t=0)")
    plt.show()

    # Box plot
    # 2. Reshape (melt) the dataframe so Seaborn can easily plot the two timepoints side-by-side
    df_melted = pd.melt(df, value_vars=['signal_t0', 'signal_t200'],
                        var_name='Timepoint', value_name='Signal')

    # Clean up labels for a publication-ready look
    df_melted['Timepoint'] = df_melted['Timepoint'].replace({
        'signal_t0': 't = 0s',
        'signal_t200': 't = 200s'
    })

    # 3. Create the box plot
    fig_box, ax = plt.subplots(1, 1, figsize=(6, 5))
    sns.set_theme(style="whitegrid")  # Clean background theme

    sns.boxplot(
        x='Timepoint',
        y='Signal',
        data=df_melted,
        palette=['#4C72B0', '#55A868'],
        width=0.4,
        showmeans=True,  # Optional: shows a marker for the mean alongside the median line
        flierprops={"marker": "o", "markerfacecolor": "white", "markeredgecolor": "black"},
        meanprops={
            "marker": "X",  # Change marker shape to an 'X'
            "markerfacecolor": "red",
            "markeredgecolor": "darkred",
            "markersize": 8
        }
    )

    # 4. Styling and Labels
    ax.set(xlabel='Timepoint', ylabel='Attractant', title='Attractant Signal at t = 0s vs t = 200s')

    # Remove top and right borders for a cleaner aesthetic
    sns.despine(top=True, right=True)

    plt.tight_layout()
    plt.show()

    return fig_box


def metric_s(time, s_data: np.ndarray) -> tuple[float, float, float]:
    """Return final variability, final mean, and initial mean gradient.

    ``s_data`` has shape ``(steps, N)``, where each column represents one
    bacterium. The final metrics are averaged over the last five seconds. The
    gradient is fitted to the population mean over the first 50 seconds.
    """
    time = np.asarray(time, dtype=float)
    s_data = np.asarray(s_data, dtype=float)

    if time.ndim != 1:
        raise ValueError('time must be a one-dimensional array.')
    if s_data.ndim != 2:
        raise ValueError('s_data must have shape (steps, N).')
    if s_data.shape[0] != time.size:
        raise ValueError('time and s_data must have the same number of steps.')
    if time.size < 2:
        raise ValueError('At least two timepoints are required.')
    if s_data.shape[1] == 0:
        raise ValueError('s_data must contain at least one bacterium.')
    if not np.all(np.isfinite(time)) or not np.all(np.isfinite(s_data)):
        raise ValueError('time and s_data must contain only finite values.')
    if np.any(np.diff(time) <= 0):
        raise ValueError('time must be strictly increasing.')

    population_mean = np.mean(s_data, axis=1)
    population_sd = np.std(s_data, axis=1)

    final_mask = time >= time[-1] - 5.0
    sd = float(np.mean(population_sd[final_mask]))
    plateau = float(np.mean(population_mean[final_mask]))

    initial_mask = time <= time[0] + 5
    initial_time = time[initial_mask]
    initial_mean = population_mean[initial_mask]
    grad = float(np.polyfit(initial_time, initial_mean, deg=1)[0])

    return sd, plateau, grad


def _plot_speeds(data_path, labels=None):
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
    fig, ax = plt.subplots(1, 3, sharex=True, figsize=(12, 4))
    for index, label in zip(selected_indices, labels):
        ax[0].plot(speeds, metrics['sd'][index], marker='o', label=label)
        ax[1].plot(
            speeds, metrics['plateau'][index], marker='o', label=label
        )
        ax[2].plot(speeds, metrics['rate'][index], marker='o', label=label)

    ax[0].set(ylabel='SD', title='SD from last 5 s', ylim=(0, 0.6))
    ax[1].set(ylabel='Mean', title='Mean from last 5 s')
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
