from copy import deepcopy

import matplotlib.pyplot as plt
import numpy as np

import configs
import helper
import motor
import analysis
from utils import experiments


def test_v_cw_align():
    """
    Test cw aligns with v > 0.
    :return:
    """
    np.random.seed(0)
    # Configs
    time_config = configs.TimeConfig(t=20, dt=0.001, unit='s')
    motor_config = configs.fn_motor_config
    bac_config = configs.BacteriaConfig(S_st=0.5, a_st=0.5)
    input_config = configs.InputConfig(start=10, base=0.5, amp=0.9, end=10.1)

    steps, time = helper.get_timestep(time_config)

    # Run bacteria shell
    s_data, k_data, a_data, _ = experiments.run_bacteria(bac_config, None, time_config, input_config)

    # Run multiple motors on a_data
    # Add naive noise random to a.
    n = 2
    noise = np.random.normal(loc=0.0, scale=0.1, size=(n, steps))  # TODO: tune

    # Make impulse at t=10s
    # arr_input = helper.get_input(input_config, time_config)

    arr_a_array = np.tile(a_data, (n, 1))
    arr_a_array += noise

    # Empty
    m_data = np.zeros((n, steps))
    m_cw_data = np.zeros((n, steps))
    cw_bias_data = np.zeros(steps, )

    # Do this to 100 cells.

    for i in range(n):
        m = motor.assemble_motor(motor_config, time_config)  # TODO: make n matrix calc.
        for j in range(steps):
            i_input = arr_a_array[i, j]
            m.step(i_input)
            m_data[i, j] = m.get_v()
            m_cw_data[i, j] = m.get_cw()

    cw_bias_data = m_data

    pl, ax = plt.subplots(3, 1)
    ax[0].plot(time, s_data)

    # TODO: plot CW bias
    for i in range(n):
        ax[1].plot(time, m_data[i])
        ax[2].plot(time, m_cw_data[i])
    # ax[1].plot(time, m_data[1])

    pl.show()

def test_lif(amp):
    np.random.seed(0)
    # Configs
    time_config = configs.TimeConfig(t=10, dt=0.001, unit='s')
    motor_config = configs.lif_motor_config
    input_config = configs.InputConfig(start=0.1, base=0, amp=amp, end=-1, noise_sd=0, noise_type=None)

    steps, time = helper.get_timestep(time_config)
    input_current = helper.get_input(input_config, time_config)
    lif = motor.assemble_motor(motor_config, time_config)

    voltage = np.zeros(steps)
    for step, current in enumerate(input_current):
        lif.step(current)
        voltage[step] = lif.get_v()

    fig, ax = plt.subplots()
    ax.plot(time, voltage)
    ax.set(
        xlabel=f'time ({time_config.unit})',
        ylabel='v',
        title='LIF motor voltage',
    )
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.show()


def tune_lif():
    """
    CW = lif.fire is True
    Bias(CW) = time spent in CW/entire time

    Task: tune LeakyIntegrateFire(MotorConfig)
    This code is a clean version of tuned lif, not the tuning process.
    - Tune k s.t. when i = 0.5, Bias(CW) ≈ 0.1, when i = 2, Bias(CW) ≈ 0.7. The bias increase appx. linearly over domain i [0.5, 2]/
    - Tune reset and threshold only if necessary. Minimize parameter change.

    Plot of Bias(CW) over i, and lif state v(t) when i=0.5, 1, 1.5, 2.
    Print tuned config
    """
    time_config = configs.TimeConfig(t=10, dt=0.001, unit='s')
    motor_config = deepcopy(configs.lif_motor_config)
    motor_config.width = 2.25
    motor_config.reset = 0.86

    steps, time = helper.get_timestep(time_config)

    def run_lif(input_current):
        lif = motor.assemble_motor(motor_config, time_config)
        voltage = np.zeros(steps)
        is_cw = np.zeros(steps, dtype=bool)

        for step in range(steps):
            lif.step(input_current)
            voltage[step] = lif.get_v()
            is_cw[step] = lif.fire

        return voltage, is_cw.mean()

    input_currents = np.linspace(0.5, 2, 31)
    cw_bias = np.array([
        run_lif(input_current)[1]
        for input_current in input_currents
    ])

    fig, (bias_axis, voltage_axis) = plt.subplots(2, 1, figsize=(8, 8))
    bias_axis.plot(input_currents, cw_bias)
    bias_axis.set(
        xlabel='input current',
        ylabel='Bias(CW)',
        title='CW bias over input current',
    )
    bias_axis.grid(alpha=0.3)

    for input_current in (0.5, 1, 1.5, 2):
        voltage, _ = run_lif(input_current)
        voltage_axis.plot(time, voltage, label=f'i={input_current:g}')

    voltage_axis.set(
        xlabel=f'time ({time_config.unit})',
        ylabel='v',
        title='LIF motor voltage',
    )
    voltage_axis.grid(alpha=0.3)
    voltage_axis.legend()

    print('Tuned LIF config:')
    print(vars(motor_config))

    fig.tight_layout()
    fig.show()


if __name__ == '__main__':
    # test_v_cw_align()
    tune_lif()
