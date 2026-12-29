import json
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as stats
import seaborn as sns

from utils.experiments import run_chemotaxis_skim, run_motor, run_bacteria, run_chemotaxis1D, run_chemotaxis2D, run_freq_input
from utils.graphics import plot_2d_env, plot_phase_diagram, plot_chemotaxis1D, plot_chemotaxis2D, plot_freq_input

if __package__:
    from . import configs, helper, motor, experiments
else:
    import sys

    project_root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(project_root))
    from utils import (configs, helper, motor)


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


def controller_decay_rate(b_cfg):
    """Signed decay rate of a small activity error at constant, positive S."""
    a = b_cfg.i_st
    return b_cfg.c * b_cfg.n * a * (1 - a)


def controller_step_area(controller, b_cfg, t_cfg, s0, s1, *, tolerance=1e-8):
    """Integrate i_st - i until all parallel step responses return to the set point."""
    s0, s1 = np.broadcast_arrays(np.asarray(s0, dtype=float), np.asarray(s1, dtype=float))
    if not np.all(np.isfinite(s1) & (s1 > 0)):
        raise ValueError('Final concentrations must be positive and finite.')
    agents = controller(configs.PopulationConfig(n=s0.size), b_cfg, None, t_cfg)
    agents._initialize(s0.ravel())
    final = s1.ravel()
    area = np.zeros(s0.size)
    for _ in range(helper.get_step(t_cfg) - 1):
        agents.step(final)
        error = b_cfg.i_st - agents.get_i()
        area += error * t_cfg.dt
        if np.all(np.abs(error) < tolerance):
            return area.reshape(s0.shape)
    raise RuntimeError('The controller did not settle within the specified time.')


def controller_step_error(b_cfg, t_cfg, stimulus):
    """Return elapsed time and activity error from onset until the next input change."""
    signal, _, activity, _ = run_bacteria(b_cfg, None, t_cfg, stimulus)
    changes = np.flatnonzero(np.diff(signal)) + 1
    if stimulus.noise_type is not None or not changes.size:
        raise ValueError('Use a noise-free step or pulse with an initial baseline.')
    start = changes[0]
    stop = changes[1] if changes.size > 1 else len(signal)
    error = activity[start:stop] - b_cfg.i_st
    return np.arange(len(error)) * t_cfg.dt, error


def e_folding_time(time, error):
    """Interpolate the first decay to 1/e of the initial magnitude, or NaN if absent."""
    magnitude = np.abs(error)
    target = magnitude[0] / np.e
    crossings = np.flatnonzero(magnitude <= target)
    if target == 0 or not crossings.size:
        return np.nan
    j = crossings[0]
    fraction = (magnitude[j - 1] - target) / (magnitude[j - 1] - magnitude[j])
    return time[j - 1] - time[0] + fraction * (time[j] - time[j - 1])


def _controller_pulse_limit(cfg, pulse, time):
    """Analytical limiting activity for a positive, noise-free pulse at i_st = 0.5."""
    if (cfg.i_st != 0.5 or pulse.noise_type is not None or
            not 0 < pulse.base < pulse.amp or not 0 < pulse.start < pulse.end):
        raise ValueError('Limits require i_st=0.5 and a noise-free upward pulse from a positive baseline.')

    activity = np.full_like(time, 0.5, dtype=float)
    # n=0 makes activity independent of S. Infinite c restores the set point
    # immediately, apart from the two switching instants.
    if cfg.n == 0 or np.isinf(cfg.c):
        return activity

    # Infinite n: log(K) moves at +/- c/2 until K reaches the stimulus.
    # A short pulse ends before K can reach the upper level.
    duration = pulse.end - pulse.start
    if cfg.c > 0:
        duration = min(duration, 2 * np.log(pulse.amp / pulse.base) / cfg.c)
    activity[(time >= pulse.start) & (time < pulse.start + duration)] = 0
    if cfg.c > 0:
        activity[(time >= pulse.end) & (time < pulse.end + duration)] = 1
    return activity


def controller_pulse_response(b_cfg, t_cfg, pulse, *, n_values, c_values):
    """Vary n and c separately. Use np.inf for the continuous-model limits."""
    time = np.arange(helper.get_step(t_cfg)) * t_cfg.dt
    fig, ax = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(11, 4), layout='constrained')
    for panel, parameter, values, fixed in [
        (ax[0], 'n', n_values, f'c = {b_cfg.c:g}'),
        (ax[1], 'c', c_values, f'n = {b_cfg.n:g}'),
    ]:
        panel.axvspan(pulse.start, pulse.end, color='0.93')
        panel.axhline(b_cfg.i_st, color='0.4', ls='--', lw=1)
        for value in values:
            cfg = replace(b_cfg, **{parameter: value})
            if cfg.n == 0 or np.isinf(value):
                activity = _controller_pulse_limit(cfg, pulse, time)
            else:
                _, _, activity, _ = run_bacteria(cfg, None, t_cfg, pulse)
            if np.isinf(value):
                panel.step(time, activity, where='post', ls='--', label=rf'${parameter} \to \infty$')
            else:
                panel.plot(time, activity, label=f'{parameter} = {value:g}')
        panel.set(title=f'Vary {parameter} ({fixed})', xlabel=f'Time ({t_cfg.unit})',
                  xlim=(0, t_cfg.t), ylim=(-0.04, 1.04))
        panel.legend(loc='upper right', frameon=False)

    ax[0].set_ylabel('Controller activity $i(t)$')
    fig.suptitle(f'Stimulus S = {pulse.amp:g} during the shaded interval, {pulse.base:g} otherwise')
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


def chemotaxis_skim(b_cfg, m_cfg, e_cfg, t_cfg, if_cfg):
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
    time, e, s_data, m_data, c_data, cw_data, k_data, i_data = run_chemotaxis_skim(
        b_cfg, m_cfg, e_cfg, t_cfg, if_cfg
    )

    fig_2d, ax_2d = plt.subplots(figsize=(7, 6))
    plot_2d_env(e, ax_2d, c_data)  # TODO: , time=time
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

def chemotaxis1D(env, o_cfg, t_cfg, if_cfg, r_cfg):
    time, _, data = run_chemotaxis1D(env, o_cfg, t_cfg, if_cfg, r_cfg)
    fig = plot_chemotaxis1D(time, env, data)
    return fig


def chemotaxis2D(p_cfg, b_cfg, m_cfg, e_cfg, t_cfg, if_cfg, r_cfg):
    time, env, data = run_chemotaxis2D(
        p_cfg,
        b_cfg,
        m_cfg,
        e_cfg,
        t_cfg,
        if_cfg,
        r_cfg
    )
    figs = plot_chemotaxis2D(time, env, data)
    return figs



def freq_input(t_cfg, r_cfg, m_cfg_list, i_noise_cfg=None):
    amps, data = run_freq_input(t_cfg, r_cfg, m_cfg_list, i_noise_cfg)
    fig = plot_freq_input(amps, data)
    return fig, data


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
    fig0, fig1, fig2, fig3 = plot_freq_input(motor_config, time_config, input_cfg)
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
    fig0, fig1, fig2, fig3 = plot_freq_input(m_cfg, t_cfg, i_cfg)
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

    chemo_fig0, fig = chemotaxis_skim(bacteria_config, fn_motor_config, env_config, time_config, if_config)
    chemo_fig0.show()
    fig.show()


def demo_chemo_lif():
    motor_config = lif_motor_config
    time_config = configs.TimeConfig(t=60, dt=0.001, unit='s')
    bacteria_config = configs.BacteriaConfig(S_st=0.5, a_st=0.5)
    env_config = configs.EnvironmentConfig(r_um=150, s_max=1)
    if_config = configs.InterfaceConfig(random=False, speed_um_per_s=25, angle_deg_per_s=1000)
    chemo_fig0, fig = chemotaxis_skim(bacteria_config, motor_config, env_config, time_config, if_config)
    chemo_fig0.show()
    fig.show()


def demo_pop_chemo(motor_config):
    for i in [50]:
        time_config = configs.TimeConfig(t=60, dt=0.001, unit='s')
        bacteria_config = configs.BacteriaConfig(S_st=0.5, a_st=0.5)
        env_config = configs.EnvironmentConfig(r_um=i, s_max=1)
        chemo_fig = chemotaxis2D(bacteria_config, motor_config, env_config, time_config)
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
    time, env, s_data, _, c_data, cw_data, k_data, i_data = run_chemotaxis_skim(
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


def autocorr(values):
    """Return the mean-centered autocorrelation at every nonnegative lag.

    The full-length autocovariance is normalized by its lag-zero value, as in
    the autocorrelation tutorial. Constant series return NaNs.
    """
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or values.size < 2 or not np.isfinite(values).all():
        raise ValueError('Autocorrelation requires at least two finite values in a 1D series.')
    if np.all(values == values[0]):
        return np.full(values.shape, np.nan)

    centered = values - values.mean()
    fft_size = 1 << (2 * values.size - 1).bit_length()
    spectrum = np.fft.rfft(centered, n=fft_size)
    corr = np.fft.irfft(spectrum * spectrum.conj(), n=fft_size)[:values.size]
    return corr / corr[0]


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
