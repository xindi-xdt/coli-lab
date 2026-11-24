import matplotlib.pyplot as plt
import numpy as np

from utils import configs, motor, helper, environment, interface, bacterium


# Input
def step_input(base, amp, time_config):
    pass


def pulse_input(base, amp, time_config):
    pass


# Motor
def motor_step_response():
    pass


def motor_ramp_response():
    pass


# Single bacteria
def single_pulse_response():
    pass


def single_step_response():
    pass


# Bacteria population
def population_pulse_response():
    pass


def population_step_response():
    pass


# Single bacteria + environment
def chemotaxis():
    pass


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
        b = bacterium.Bacterium(b_cfg, m_cfg, t_cfg)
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


def demo_neuron_behavior(neuron_cfg, time_cfg=None, input_cfg=None):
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
    fig.show()

    return fig, data

