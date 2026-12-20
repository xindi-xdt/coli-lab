from pathlib import Path

import numpy as np

if __package__:
    from . import configs
else:
    import sys

    project_root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(project_root))
    from utils import (
        configs
    )


def save_figure(fig, name, output_dir):
    """Save a figure as a PNG in ``output_dir``."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f'{name}.png', dpi=150, bbox_inches='tight')


def get_timestep(t_cfg, r_cfg):
    """
    Get timestep.
    :param t: time.
    :param dt: resolution, 1 ms | 0.001 s
    :param unit: unit of t.
    :return: num steps: int, timestep: array.
    """
    t = t_cfg.t
    dt = t_cfg.dt
    # unit = t_cfg.unit

    steps = int(t / dt + 1)
    # time = np.linspace(0, t, steps)

    # if unit == 'ms':
    #     print(f't = {t} ms, dt = {dt} ms.\n')
    # elif unit == 's':
    print(f't = {t} s, dt = {dt} s.\n')
    # else:
    #     raise NotImplementedError(f'Unit {unit} is not supported.')

    dt_rec = r_cfg.dt
    steps_rec = int(t / dt_rec + 1)
    #
    time = np.linspace(0, t, steps_rec)

    return steps, time


def get_step(time_config):
    t = time_config.t
    dt = time_config.dt
    # unit = time_config.unit

    steps = int(t / dt + 1)
    return steps


def get_steps_record(t_cfg: configs.TimeConfig, r_cfg: configs.RecordConfig):
    """dt_rec is the """
    t = t_cfg.t
    dt = t_cfg.dt
    dt_rec = r_cfg.dt

    steps_rec = int(t / dt_rec + 1)
    itv_rec = int(dt_rec / dt)
    print(f'steps rec={steps_rec} steps, record 1 point every {itv_rec} steps, dt rec={dt_rec} s')
    return steps_rec, itv_rec


def get_input(input_config, time_config):
    start = input_config.start
    end = input_config.end
    base = input_config.base
    amp = input_config.amp
    noise_sd = input_config.noise_sd
    noise_type = input_config.noise_type

    t = time_config.t
    dt = time_config.dt

    steps = int(t / dt + 1)
    arr_input = np.ones(steps) * base
    if end < 0:
        arr_input[int(start / dt):] = amp
    else:
        arr_input[int(start / dt):int(end / dt)] = amp

    if noise_type is not None:
        if noise_sd <= 0: raise ValueError(f'Noise sd={noise_sd} is not valid for noise type {noise_type}.')
        if noise_type == 'color':
            noise = get_color_noise(input_config, time_config)

        elif noise_type == 'white':
            # Create white noise
            noise = np.random.normal(loc=0, scale=noise_sd / np.sqrt(dt),
                                     size=(steps,))  # If var: np.sqrt(noise_var/dt)
        else:
            raise NotImplementedError(f'Noise type {noise_type} is not supported.')

        arr_input += noise
    return arr_input


def get_color_noise(input_config, time_config):
    noise_sd = input_config.noise_sd
    t = time_config.t
    dt = time_config.dt

    steps = int(t / dt + 1)
    noise = np.random.normal(loc=0, scale=noise_sd / np.sqrt(dt),
                             size=(steps,))
    tau_lp = 0.5
    noise_lp = np.zeros_like(noise)
    for i in range(1, steps):
        noise_lp[i] = noise_lp[i - 1] + dt / tau_lp * (
                -noise_lp[i - 1] + noise[i]
        )
    noise = noise_lp
    return noise


def get_cw_bias(cw_data, over):
    if over == 't':
        ax = 1
    elif over == 'n':
        ax = 0
    else:
        raise ValueError
    cw_bias = np.mean(cw_data > 0, axis=ax)
    return cw_bias


def get_cycle_times(freq, p_tumble):
    """Estimate CCW and CW seconds per cycle from frequency (Hz) and CW fraction.

    Occupancy includes partial cycles at the observation boundaries. Without
    a completed cycle, the per-cycle durations are undefined.
    """
    freq = np.asarray(freq, dtype=float)
    p_tumble = np.asarray(p_tumble, dtype=float)
    period = np.full_like(freq, np.nan)
    np.divide(1.0, freq, out=period, where=freq > 0)
    return (1 - p_tumble) * period, p_tumble * period


def get_cw_data(m_data, m_cfg):
    if isinstance(m_cfg, configs.FitzhughNagumo):
        cw_data = m_data > 0  # A bool matrix
    elif isinstance(m_cfg, configs.FixedLIF):
        cw_data = m_data >= m_cfg.threshold
    elif isinstance(m_cfg, configs.LeakyIntegrateFire):
        cw_data = m_data >= m_cfg.vs_threshold
    else:
        raise NotImplementedError(f'Motor type {type(m_cfg)} is not supported.')
    return cw_data


def get_random_c(e_cfg, distance=None):
    """Return random coordinate, based on env_cfg"""
    r = e_cfg.r_um
    c = np.random.uniform(-r, r, size=2)

    return c[0], c[1]


def get_tumble_count(cw_trace):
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


def cart_to_pol(c):
    """Convert polar to cartesian coordinates"""
    x = c[0]
    y = c[1]

    return np.array((np.hypot(x, y), np.arctan2(y, x)))


def pol_to_cart(c: np.ndarray):
    """Convert cartesian to polar coordinates"""
    r = c[0]  # n,
    theta = c[1]  # n,

    return np.array([r * np.cos(theta), r * np.sin(theta)])


def get_labels(e_configs):
    labels = []
    for i, e_cfg in enumerate(e_configs):
        if isinstance(e_cfg, configs.Sigmoid):
            labels.append('Sigmoid')
        elif isinstance(e_cfg, configs.Linear):
            labels.append('Linear')
        elif isinstance(e_cfg, configs.Gaussian):
            labels.append('Gaussian')
        elif isinstance(e_cfg, configs.Quadratic):
            labels.append('Quadratic')
        elif isinstance(e_cfg, configs.Saddle):
            labels.append('Saddle')
        elif isinstance(e_cfg, configs.Hotpot):
            labels.append('Hotpot')

    return labels
