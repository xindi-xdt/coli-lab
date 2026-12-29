import matplotlib.pyplot as plt
import numpy as np

from utils import configs, motor, helper, environment, interface, optimizer, graphics
from utils.helper import get_tumble_count


# Single bacteria + environment
def test_neuron_works(neuron_cfg, time_cfg=None, input_cfg=None):
    """
    Inject a constant input, observe behavior of v_m, and perhaps some other parameters.

    Optional time_cfg, input_cfg
    :return:
    """
    if time_cfg is None:
        time_cfg = configs.TimeConfig(t=10, dt=0.001, unit='s')
    if input_cfg is None:
        input_cfg = configs.InputConfig(base=0, amp=1, start=0, end=-1, noise_sd=0, noise_type=None)

    neuron = motor.assemble_motor(neuron_cfg, time_cfg)

    steps, time = helper.get_timestep(time_cfg)

    input_arr = helper.get_input(input_cfg, time_cfg)

    initial_state = np.asarray(neuron.state).reshape(-1)
    data = np.zeros((steps, initial_state.size))

    for i in range(steps):
        neuron.step(input_arr[i], fetch=None)

        state = np.asarray(neuron.state).reshape(-1)
        if state.size != data.shape[1]:
            raise ValueError(
                "Neuron state size changed during the simulation: "
                f"expected {data.shape[1]}, got {state.size}."
            )
        data[i] = state

    fig, axes = plt.subplots(data.shape[1], 1, squeeze=False)

    for state_index, ax in enumerate(axes[:, 0]):
        ax.plot(time, data[:, state_index])
        ax.set_ylabel(f"state[{state_index}]")

    axes[-1, 0].set_xlabel("time")
    fig.tight_layout()

    return fig, data


def test_pop_chemotaxis_works(neuron_cfg, if_cfg=None, t_cfg=None, e_cfg=None):
    """
    I have a population of neurons performing chemotaxis, either individually or being affected by adjacent neurons.
    :param neuron_cfg: neuron config file (neuron == motor in code)
    :param if_cfg: interface config file
    :param t_cfg: time config file
    :param e_cfg: environment config file
    :return:
    """
    n = 100

    np.random.seed(0)
    if t_cfg is None:
        t_cfg = configs.TimeConfig(t=30, dt=0.001, unit='s')
    if e_cfg is None:
        e_cfg = configs.EnvironmentConfig(r_um=200, s_max=1)
    m_cfg = neuron_cfg
    if if_cfg is None:
        if_cfg = configs.InterfaceConfig(random=True, speed_um_per_s=25, angle_deg_per_s=1000, cross_talk=False)

    ###
    steps, time = helper.get_timestep(t_cfg)
    bs = []
    env = environment.Environment(e_cfg)

    simulation = interface.EnvBacInterface3(
        env=env, agents=bs, itf_cfg=if_cfg
    )
    s0 = 0.5
    # s0 = simulation.get_s()
    b_cfg = configs.BacteriaConfig(S_0=s0, a_st=0.5)

    for i in range(n):
        b = optimizer.Bacterium(b_cfg, m_cfg, t_cfg)
        bs.append(b)

    s_data = np.zeros((steps, n))
    k_data = np.zeros((steps, n))
    i_data = np.zeros((steps, n))
    m_data = np.zeros((steps, n))
    c_data = np.zeros((steps, n, 2))
    cw_data = np.zeros((steps, n), dtype=bool)

    for step in range(steps):
        s_data[step], c_data[step] = simulation.step()
        for i in range(n):
            k_data[step] = simulation.agents[i].get_k()
            i_data[step] = simulation.agents[i].get_i()
            m_data[step] = simulation.agents[i].get_m()
            cw_data[step] = simulation.agents[i].motor.get_cw()

    # return time, env, s_data, m_data, c_data, cw_data, k_data, i_data
    ###

    fig0, ax0 = plt.subplots(1, 1, sharex=True, figsize=(7, 6))
    # Sample the radially symmetric concentration field over the circular dish.
    e_r = env.r
    axis_values = np.linspace(-e_r, e_r, 201)
    x_grid, y_grid = np.meshgrid(axis_values, axis_values)
    radial_distance = np.hypot(x_grid, y_grid)
    inside_dish = radial_distance <= e_r
    concentration = np.full(radial_distance.shape, np.nan)
    concentration[inside_dish] = np.fromiter(
        (env.get_s(radius) for radius in radial_distance[inside_dish]),
        dtype=float,
        count=np.count_nonzero(inside_dish),
    )

    field = ax0.pcolormesh(
        x_grid, y_grid, concentration, shading='auto', cmap='viridis'
    )
    dish_boundary = plt.Circle(
        (0, 0), e_r, fill=False, color='black', linewidth=1.5
    )
    ax0.add_patch(dish_boundary)
    if n <= 5:
        for i in range(n):
            ax0.plot(
                c_data[:, i, 0], c_data[:, i, 1], color='white', linewidth=1.2,
                label=f'trajectory{i + 1}',
            )
            ax0.scatter(
                *c_data[0, i], color='tab:green', s=40, zorder=3, label='start'
            )
            ax0.scatter(
                *c_data[-1, i], color='tab:red', s=40, zorder=3, label='end'
            )
    else:
        for i in range(n):
            ax0.scatter(
                *c_data[0, i], color='tab:green', s=40, zorder=3)
            ax0.scatter(
                *c_data[-1, i], color='tab:red', s=40, zorder=3)
    ax0.set(
        xlabel='x (μm)',
        ylabel='y (μm)',
        title='Trajectory through concentration field',
        xlim=(-e_r, e_r),
        ylim=(-e_r, e_r),
        aspect='equal',
    )
    ax0.legend(loc='best')
    fig0.colorbar(field, ax=ax0, label='S')

    fig0.suptitle('Chemotaxis response')
    fig0.show()


def test_network_works():
    pass


def demo_neuron_behavior(n_cfg, t_cfg=None, i_cfg=None):
    """
    Neuron v over time, default input is 1 from t=0.
    :param n_cfg:
    :param t_cfg:
    :param i_cfg:
    :return:
    """
    if t_cfg is None:
        t_cfg = configs.TimeConfig(t=10, dt=0.001, unit='s')
    if i_cfg is None:
        i_cfg = configs.InputConfig(base=1, amp=0, start=0, end=0, noise_sd=0, noise_type=None)

    data, cw_data, vs_data = run_motor(n_cfg, i_cfg, t_cfg)

    time, _ = helper.get_timestep(t_cfg)

    n_row = 2

    fig, ax = plt.subplots(n_row, 1, sharex=True)
    ax[0].plot(time, data, label='v')

    if isinstance(n_cfg, configs.FitzhughNagumo):
        ax[0].plot(time, vs_data, label=r'v$s$')

    graphics.plot_cw(time, cw_data, ax=ax[1])

    ax[-1].set_xlabel("time")

    fig.tight_layout()
    fig.show()

    return fig, data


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
    arr_input = arr_input.reshape(-1, 1)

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


def run_inputs(m_cfg, t_cfg, i_noise_cfg, r_cfg):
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
    steps, time = helper.get_timestep(t_cfg, r_cfg)

    amp_start = 0
    amp_stop = 1
    amp_itv = 0.1
    amp_steps = int((amp_stop - amp_start) / amp_itv + 1)
    amps = np.linspace(amp_start, amp_stop, amp_steps)

    m_data = np.zeros((amp_steps, steps))
    cw_data = np.zeros((amp_steps, steps))
    ms_data = np.zeros((amp_steps, steps))

    for i in range(amp_steps):
        if i_noise_cfg is None:
            noise_sd = 0
            noise_type = None
        else:
            noise_sd = i_noise_cfg.noise_sd
            noise_type = i_noise_cfg.noise_type
        input_config = configs.InputConfig(start=0.1, base=0, amp=amps[i], noise_sd=noise_sd,
                                           noise_type=noise_type)  # TODO: fails for amp=[1,2]
        m_data[i], cw_data[i], ms_data[i] = run_motor(m_cfg, input_config, t_cfg)

    # 3. Plot Frequency = count / time
    freq = np.zeros(amp_steps)
    for i in range(amp_steps):
        freq[i] = get_tumble_count(cw_data[i])

    freq = freq / t  # Only supports unit = s

    cw_bias = helper.get_cw_bias(cw_data, over='t')

    return amps, freq, cw_bias


def run_bacteria_traces(b_cfg, m_cfg, t_cfg, stimulus):
    """Drive one Bacteria agent per column of a (time, agent) input array."""
    stimulus = np.asarray(stimulus, dtype=float)
    if stimulus.ndim != 2 or stimulus.shape[0] != helper.get_step(t_cfg):
        raise ValueError('Expected one row per time sample, including t=0.')
    if np.any(stimulus[0] <= 0):
        raise ValueError('Each initial stimulus must be positive to initialize K.')

    population = configs.PopulationConfig(n=stimulus.shape[1])
    agents = optimizer.Bacteria(population, b_cfg, m_cfg, t_cfg)
    agents._initialize(stimulus[0])
    data = {'s': stimulus, 'k': np.empty_like(stimulus), 'i': np.empty_like(stimulus),
            'm': np.full_like(stimulus, np.nan), 'cw': np.zeros_like(stimulus, dtype=bool)}
    for j, sample in enumerate(stimulus):
        if j:
            agents.step(sample)
        data['k'][j] = agents.get_k()
        data['i'][j] = agents.get_i()
        if m_cfg is not None:
            data['m'][j] = agents.get_m()
            data['cw'][j] = agents.get_cw()
    return data


def run_bacteria(b_cfg, m_cfg, t_cfg, i_cfg):
    """Return S, K, activity and motor voltage for one input trace."""
    stimulus = helper.get_input(i_cfg, t_cfg)
    data = run_bacteria_traces(b_cfg, m_cfg, t_cfg, stimulus[:, None])
    return tuple(data[key][:, 0] for key in ('s', 'k', 'i', 'm'))


def run_opt(o_cfg, m_cfg, e_cfg, t_cfg, if_cfg):
    """Run optimization, dispatch for specific optimizers."""
    # Recognize optimizer
    assert isinstance(o_cfg, configs.OptimizerConfig)
    if isinstance(o_cfg, configs.AdaptiveIntegrateFire):
        return run_aif_opt(o_cfg, e_cfg, t_cfg, if_cfg)
    elif isinstance(o_cfg, configs.BacteriaConfig):
        return run_chemotaxis_skim(o_cfg, m_cfg, e_cfg, t_cfg, if_cfg)
    elif isinstance(o_cfg, configs.GradientDescent):
        pass
    return None


def run_aif_opt(o_cfg, e_cfg, t_cfg, if_cfg, *, p_cfg=None):
    """Use the AIF population size unless a separate population is supplied."""
    steps, time = helper.get_timestep(t_cfg)
    e = environment.build_env(e_cfg)

    sim = interface.EnvAifInterface2D(env=e, o_cfg=o_cfg, if_cfg=if_cfg, t_cfg=t_cfg, p_cfg=p_cfg)

    n = sim.N
    cw_data = np.zeros((steps, n), dtype=bool)
    c_data = np.zeros((steps, 2, n))
    s_data = np.zeros((steps, n), dtype=np.float64)

    s_data[0], c_data[0] = sim.get_data()
    cw_data[0] = sim.agent.get_cw()
    for i in range(1, steps):
        s_data[i], c_data[i] = sim.step() # TODO: record first, then step?
        cw_data[i] = sim.agent.get_cw()

    data = {'cw': cw_data, 'c': c_data, 's': s_data}
    return time, e, data


def run_chemotaxis_skim(b_cfg, m_cfg, e_cfg, t_cfg, if_cfg):
    """Run one bacterium and return the environment and recorded signals. """
    steps, time = helper.get_timestep(t_cfg)
    e = environment.build_env(e_cfg)

    p_cfg = configs.PopulationConfig(n=1)

    simulation = interface.EnvBacInterface2D(
        env=e, b_cfg=b_cfg, if_cfg=if_cfg, m_cfg=m_cfg, t_cfg=t_cfg, p_cfg=p_cfg
    )
    s_data = np.zeros((steps, 1))
    k_data = np.zeros((steps, 1))
    i_data = np.zeros((steps, 1))
    m_data = np.zeros((steps, 1))
    c_data = np.zeros((steps, 2, 1))
    cw_data = np.zeros((steps, 1), dtype=bool)

    for i in range(steps):
        s_data[i], c_data[i] = simulation.step()
        k_data[i] = simulation.agent.get_k()
        i_data[i] = simulation.agent.get_i()
        m_data[i] = simulation.agent.get_m()
        cw_data[i] = simulation.agent.get_cw()

    return time, e, s_data, m_data, c_data, cw_data, k_data, i_data

def run_chemotaxis1D(env, o_cfg, t_cfg, if_cfg, r_cfg = None):
    np.random.seed(0)
    steps, time = helper.get_timestep(t_cfg, r_cfg)
    steps_rec, itv_rec = helper.get_steps_record(t_cfg, r_cfg)
    # env = environment.build_env(e_cfg)
    N = o_cfg.N

    sim = interface.Interface1D(env, o_cfg, if_cfg, t_cfg)

    s_data = np.zeros((steps_rec, N))
    c_data = np.zeros((steps_rec, N))
    cw_data = np.zeros((steps_rec, N), dtype=bool)

    s_data[0], c_data[0] = sim.get_data()

    for i in range(1, steps):
        if i % itv_rec == 0:
            j = int(i // itv_rec)
            s_data[j], c_data[j] = sim.step()
            cw_data[j] = sim.agent.get_cw()
        else:
            sim.step()

    data = {'s': s_data, 'c': c_data, 'cw': cw_data}
    return time, env, data


def run_chemotaxis2D(p_cfg, o_cfg, m_cfg, e_cfg, t_cfg, if_cfg, r_cfg):
    """
    :return: time, env, data
    """
    np.random.seed(0)
    steps, time = helper.get_timestep(t_cfg, r_cfg)
    steps_rec, itv_rec = helper.get_steps_record(t_cfg, r_cfg)

    env = environment.build_env(e_cfg)
    N = p_cfg.n
    if isinstance(o_cfg, configs.BacteriaConfig):
        simulation = interface.EnvBacInterface2D(env=env, b_cfg=o_cfg, if_cfg=if_cfg, m_cfg=m_cfg, t_cfg=t_cfg,
                                                 p_cfg=p_cfg)
    elif isinstance(o_cfg, configs.AdaptiveIntegrateFire):
        simulation = interface.EnvAifInterface2D(env=env, o_cfg=o_cfg, if_cfg=if_cfg, t_cfg=t_cfg, p_cfg=p_cfg)
    elif isinstance(if_cfg, configs.GdInterfaceConfig):
        simulation = interface.EnvGdInterface2D(env, o_cfg, if_cfg, t_cfg, p_cfg)
    else:
        raise NotImplementedError

    s_data = None
    rec_type = r_cfg.metric
    if rec_type is None:
        s_data = np.zeros((steps_rec, N))
    elif rec_type == 'mean':
        s_data = np.zeros((steps_rec,))

    c_data = np.zeros((steps_rec, 2, N))
    cw_data = np.zeros((steps_rec, N), dtype=bool)

    # Initialize i=0
    if rec_type is None:
        s_data[0], c_data[0] = simulation.get_data()
    elif rec_type == 'mean':
        s_0, _ = simulation.get_data()
        s_data[0] = np.mean(s_0)
    if isinstance(o_cfg, configs.GradientDescent):
        for i in range(1, steps):
            if i % itv_rec == 0:
                j = int(i // itv_rec)
                s_data[j], c_data[j] = simulation.step()
            else:
                simulation.step()
    else:
        if rec_type is None:
            for i in range(1, steps):
                if i % itv_rec == 0:
                    j = int(i // itv_rec)
                    s_data[j], c_data[j] = simulation.step()
                    cw_data[j] = simulation.agent.get_cw()
                else:
                    simulation.step()
        elif rec_type == 'mean':
            for i in range(1, steps):
                s_i, _ = simulation.step()
                s_data[i] = np.mean(s_i)
        else:
            raise NotImplementedError

    data = {'s': s_data, 'c': c_data, 'cw': cw_data}

    return time, env, data

def run_freq_input(t_cfg, r_cfg, m_cfg_list, i_noise_cfg):
    inputs = np.zeros((1, 11), dtype=float)
    freq_data = np.zeros((2, 11), dtype=float)
    p_tumble_data = np.zeros_like(freq_data)
    labels = []

    for idx, m_cfg in enumerate(m_cfg_list):
        inputs[0], freq_data[idx], p_tumble_data[idx] = run_inputs(
            m_cfg, t_cfg, i_noise_cfg, r_cfg
        )
        label = m_cfg.name
        labels.append(label)
        # if isinstance(m_cfg, configs.FitzhughNagumo):
        #     label = 'FN'
        # elif isinstance(m_cfg, configs.LeakyIntegrateFire):
        #     label = 'LIF'
        # else:
        #     raise NotImplementedError
        # ax[0].plot(inputs[0], freq_data[idx], label=label, marker='o')
        # ax[1].plot(inputs[0], p_tumble_data[idx], label=label, marker='o')
    data = {'f': freq_data, 'p': p_tumble_data, 'labels': labels}
    return inputs, data

def sample_pop_attractant(p_cfg, b_cfg, m_cfg, e_cfg, t_cfg, if_cfg, sample_steps):
    """Return times and population mean attractant at selected integration steps.

    Step zero is the initial state. The simulation advances through every step
    up to the last sample, using ``t_cfg.dt`` as its time step.
    """
    sample_steps = np.asarray(sample_steps)
    if (
        sample_steps.ndim != 1
        or sample_steps.size == 0
        or not np.issubdtype(sample_steps.dtype, np.integer)
        or sample_steps[0] < 0
        or sample_steps[-1] >= helper.get_step(t_cfg)
        or np.any(sample_steps[1:] <= sample_steps[:-1])
    ):
        raise ValueError('sample_steps must be increasing integer steps within the simulation.')

    np.random.seed(0)
    env = environment.build_env(e_cfg)
    simulation = interface.EnvBacInterface2D(env, b_cfg, if_cfg, m_cfg, t_cfg, p_cfg)
    s_mean = np.empty(sample_steps.size)

    previous_step = 0
    for i, step in enumerate(sample_steps):
        for _ in range(previous_step, step):
            simulation.advance()
        s_mean[i] = simulation.get_s().mean()
        previous_step = step

    return sample_steps * t_cfg.dt, s_mean
