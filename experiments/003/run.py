# Tuning bacteria model
# from locale import k
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

if __package__:
    from .. import analyses, configs, helper
else:
    import sys

    project_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(project_root))
    from utils import analyses, configs, helper

path = Path(__file__).resolve().parent / 'artifacts/'

fn_motor_config = configs.FitzhughNagumo(tau_v=0.0025, tau_w=0.25, m=3, k=12,
                                         w0=-0.2, perturb=False)

fn_motor_config2 = configs.FitzhughNagumo(
    tau_v=0.0025,
    tau_w=0.245,
    m=4.2,
    k=12,
    w0=-0.2,
    perturb=False,
)

lif_motor_config = configs.LeakyIntegrateFire(
    k1=7,
    k2=25,
)

TIME_CONFIG = configs.TimeConfig(t=200, dt=0.001, unit='s')
global_pop_config = configs.PopulationConfig(n=10)


def demo_single_input_response(bacteria_config, suffix):
    time_config = configs.TimeConfig(t=10, dt=0.001, unit='s')
    # TODO: bacteria's S cannot be 0, then a cannot recover - why is that?
    # Input configs
    pulse_pos = configs.InputConfig(start=1, base=0.5, amp=0.9, end=1.1, noise_sd=0, noise_type=None)
    pulse_neg = configs.InputConfig(start=1, base=0.5, amp=0.1, end=1.1, noise_sd=0, noise_type=None)
    step_pos = configs.InputConfig(start=1, base=0.5, amp=0.9, end=-1, noise_sd=0, noise_type=None)
    step_neg = configs.InputConfig(start=1, base=0.5, amp=0.1, end=-1, noise_sd=0, noise_type=None)
    input_configs = {
        'pulse_pos': pulse_pos,
        'pulse_neg': pulse_neg,
        'step_pos': step_pos,
        'step_neg': step_neg,
    }

    for input_name, input_config in input_configs.items():
        fig1 = analyses.input_response(
            bacteria_config, fn_motor_config,
            time_config, input_config,
        )
        fig1.show()
        helper.save_figure(fig1, f'input={input_name}' + suffix, path)


def demo_dif_x(x_list, x_name):
    i_st_standard = 0.5
    c_standard = 1
    n_standard = 6
    if x_name == 'n':
        for x in x_list:
            b_cfg = configs.BacteriaConfig(a_st=i_st_standard, c=c_standard, n=x)
            demo_single_input_response(b_cfg, suffix=f'-n={x}')
    elif x_name == 'i_st':
        for x in x_list:
            b_cfg = configs.BacteriaConfig(a_st=x, c=c_standard, n=n_standard)
            demo_single_input_response(b_cfg, suffix=f'-i_st={x}')
    elif x_name == 'c':
        for x in x_list:
            b_cfg = configs.BacteriaConfig(a_st=i_st_standard, c=x, n=n_standard)
            demo_single_input_response(b_cfg, suffix=f'-c={x}')


def demo_tune_bacteria():
    ist_list = [0.1, 0.5, 0.9]
    c_list = [0.1, 1, 1000]
    n_list = [1, 6, 100]

    demo_dif_x(ist_list, 'i_st')


def tune_fn():
    figs = tune_motor(fn_motor_config)


def tune_lif():
    figs = tune_motor(lif_motor_config)


def tune_motor(m_cfg):
    t_cfg = configs.TimeConfig(t=10, dt=0.001, unit='s')
    i_cfg = configs.InputConfig(start=0, base=0, amp=0, end=0, noise_sd=0.01,
                                noise_type=None)
    fig0, fig1, fig2, fig3 = analyses.frequency_input_curve(m_cfg, t_cfg, i_cfg)
    figures = {
        'voltage': fig0,
        'motor_output': fig1,
        'frequency': fig2,
        'tumble_probability': fig3,
    }
    if isinstance(m_cfg, configs.FitzhughNagumo):
        output_dir = path / 'tuned_fn'
    elif isinstance(m_cfg, configs.LeakyIntegrateFire):
        output_dir = path / 'tuned_lif'
    else:
        raise NotImplementedError

    output_dir.mkdir(parents=True, exist_ok=True)
    for plot, fig in figures.items():
        fig.savefig(output_dir / f'{plot}.png')
        fig.show()


def f1():
    fig = analyses.plot_phase_diagram(fn_motor_config, TIME_CONFIG, 0.4)
    fig.show()


def f2():
    """Plot frequency and P(tumble) over input."""
    time_config = configs.TimeConfig(t=10, dt=0.001, unit='s')
    f_name = 'f2'
    noise_i_config = configs.InputConfig(
        start=0,
        base=0,
        amp=0,
        end=0,
        noise_sd=0.01,
        noise_type=None,
    )
    t_cfg = time_config
    amps = np.zeros((1, 11), dtype=float)
    freq = np.zeros((2, 11), dtype=float)
    p_tumble = np.zeros_like(freq)

    fig, ax = plt.subplots(1, 2, sharex=True, figsize=(10, 5))

    for idx, m_cfg in enumerate([fn_motor_config, lif_motor_config]):
        amps[0], freq[idx], p_tumble[idx] = analyses.run_inputs(
            m_cfg, t_cfg, noise_i_config
        )
        if isinstance(m_cfg, configs.FitzhughNagumo):
            label = 'FN'
        elif isinstance(m_cfg, configs.LeakyIntegrateFire):
            label = 'LIF'
        else:
            raise NotImplementedError
        ax[0].plot(amps[0], freq[idx], label=label, marker='o')
        ax[1].plot(amps[0], p_tumble[idx], label=label, marker='o')

    ax[0].legend()
    ax[1].legend()

    ax[0].set(xlabel='Input', ylabel='Frequency')
    ax[1].set(xlabel='Input', ylabel='P(tumble)')

    ax[0].grid(alpha=0.3)
    ax[1].grid(alpha=0.3)

    fig.tight_layout()
    helper.save_figure(fig, f_name, path)
    configs.save_configs(
        path / f'{f_name}.json',
        noise_i_config=noise_i_config,
        fn_motor_config=fn_motor_config,
        lif_motor_config=lif_motor_config,
    )
    fig.show()


def plot_one_chem(m_cfg, e_cfg, if_cfg):
    """Plot single bacteria chemotaxis trace"""
    b_cfg = configs.BacteriaConfig(c=1, n=6, i_st=0.5)

    fig0, fig = analyses.chemotaxis(b_cfg, m_cfg=m_cfg, e_cfg=e_cfg, t_cfg=TIME_CONFIG, if_cfg=if_cfg)
    fig0.show()
    fig.show()


def plot_pop_chem(m_cfg, e_cfg, if_cfg):
    """Plot 100 bacteria attractant."""
    p_cfg = configs.PopulationConfig(n=100)
    b_cfg = configs.BacteriaConfig(c=1, n=6, i_st=0.5)

    t_cfg = configs.TimeConfig(t=200, dt=0.001, unit='s')

    time, env, data = analyses.run_pop_chemotaxis(
        p_cfg,
        b_cfg,
        m_cfg,
        e_cfg,
        t_cfg,
        if_cfg
    )

    fig, fig_env = analyses.plot_pop_chemotaxis(time, env, data)
    fig.show()
    fig_env.show()

    analyses.test_paired_samples_t(data['s'][0], data['s'][-1])


def demo_pop_analysis():
    """Plot 100 bacteria attractant."""
    speed = [1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50]
    # speed = [1, 25, 50]
    e1_cfg = configs.Sigmoid(r_um=100, s_max=1, k=1, k_attractant=0.3)
    e2_cfg = configs.Linear(r_um=100, s_max=1)
    e3_cfg = configs.Gaussian(r_um=100, s_max=1, k=0.3)
    e4_cfg = configs.Saddle(r_um=100, s_max=1, k=0.5)
    e_configs = [e1_cfg, e2_cfg, e3_cfg, e4_cfg]
    labels = ['Sigmoid', 'Linear', 'Gaussian', 'Quadratic']
    # e_configs = [e3_cfg, e4_cfg]
    # labels = ['Gaussian', 'Saddle']

    # e_configs = [e2_cfg]
    # labels = ['Linear']

    n_runs = len(e_configs) * len(speed)
    counter = 0

    p_cfg = configs.PopulationConfig(n=100)
    b_cfg = configs.BacteriaConfig(c=1, n=6, i_st=0.5)
    m_cfg = fn_motor_config
    t_cfg = configs.TimeConfig(t=200, dt=0.001, unit='s')

    sd = np.zeros((len(e_configs), len(speed)), dtype=float)
    plateau = np.zeros_like(sd, dtype=float)
    rate = np.zeros_like(sd, dtype=float)

    for i, e_cfg in enumerate(e_configs):
        for j, spd in enumerate(speed):
            counter += 1
            if_cfg = configs.InterfaceConfig(random=True, speed_um_per_s=spd, angle_rad_per_s=20)
            time, _, data = analyses.run_pop_chemotaxis(
                p_cfg,
                b_cfg,
                m_cfg,
                e_cfg,
                t_cfg,
                if_cfg
            )
            s_data = data['s']
            sd[i, j], plateau[i, j], rate[i, j] = analyses.metric_s(time, s_data)
            print(f'{counter / n_runs * 100:.2f}%')

    results_path = path / 'f5.json'
    path.mkdir(parents=True, exist_ok=True)
    results = {
        'duration_s': t_cfg.t,
        'population_size': p_cfg.n,
        'speeds_um_per_s': speed,
        'labels': labels,
        'sd': sd.tolist(),
        'plateau': plateau.tolist(),
        'rate': rate.tolist(),
    }
    results_path.write_text(
        json.dumps(results, indent=2) + '\n',
        encoding='utf-8',
    )

    fig = analyses._plot_speeds(results_path)
    helper.save_figure(fig, 'f5', path)
    fig.show()


def f6():
    """Plot individual and combined speed metrics from the f5 results."""
    results_path = path / 'f5.json'
    labels = ['Linear', 'Sigmoid', 'Gaussian', 'Saddle']
    colors = plt.rcParams['axes.prop_cycle'].by_key()['color'][:len(labels)]

    figs = []
    for label, color in zip(labels, colors):
        with plt.rc_context({'axes.prop_cycle': plt.cycler(color=[color])}):
            fig = analyses._plot_speeds(results_path, labels=[label])
        fig.show()
        figs.append(fig)

    with plt.rc_context({'axes.prop_cycle': plt.cycler(color=colors)}):
        combined_fig = analyses._plot_speeds(results_path, labels=labels)
    combined_fig.show()
    figs.append(combined_fig)

    return figs


def demo_one_chemo_fn_linear(v=25):
    """
    One bacteria chemotaxis, FN motor, linear environment.
    :param v: bacteria speed
    :return: None
    """
    m_cfg = fn_motor_config
    e_cfg = configs.Linear(r_um=100, s_max=1)
    if_cfg = configs.InterfaceConfig(random=False, speed_um_per_s=v, angle_rad_per_s=20)
    plot_one_chem(m_cfg, e_cfg, if_cfg)


def demo_one_chemo_fn_sigmoid(v=25):
    m_cfg = fn_motor_config
    e_cfg = configs.Sigmoid(r_um=100, s_max=1, k=1, k_attractant=0.3)
    if_cfg = configs.InterfaceConfig(random=False, speed_um_per_s=v, angle_rad_per_s=20)
    plot_one_chem(m_cfg, e_cfg, if_cfg)


def demo_pop_chemo_fn_sigmoid(v=25):
    m_cfg = fn_motor_config
    e_cfg = configs.Sigmoid(r_um=100, s_max=1, k=1, k_attractant=0.3)
    if_cfg = configs.InterfaceConfig(random=False, speed_um_per_s=v, angle_rad_per_s=20)

    plot_pop_chem(m_cfg, e_cfg, if_cfg)


def demo_pop_chemo_fn_linear(v=25):
    m_cfg = fn_motor_config
    e_cfg = configs.Linear(r_um=100, s_max=1)
    if_cfg = configs.InterfaceConfig(random=False, speed_um_per_s=v, angle_rad_per_s=20)

    plot_pop_chem(m_cfg, e_cfg, if_cfg)


def demo_pop_chemo_fn_gaussian(v=25):
    m_cfg = fn_motor_config
    e_cfg = configs.Gaussian(r_um=100, s_max=1, k=0.3)
    if_cfg = configs.InterfaceConfig(random=False, speed_um_per_s=v, angle_rad_per_s=20)

    plot_pop_chem(m_cfg, e_cfg, if_cfg)


def demo_pop_chemo_fn_saddle(v=25):
    m_cfg = fn_motor_config
    e_cfg = configs.Saddle(r_um=100, s_max=1, k=0.5)
    if_cfg = configs.InterfaceConfig(random=False, speed_um_per_s=v, angle_rad_per_s=20)

    plot_pop_chem(m_cfg, e_cfg, if_cfg)


def main():
    # demo_tune_bacteria()
    # tune_fn()
    # tune_lif()
    # f1()
    # f2()
    # f3()
    # f4()
    # demo_pop_analysis()
    # One
    # demo_one_chemo_fn_linear(v=5)

    # Pop
    # demo_pop_chemo_fn_linear()
    demo_pop_chemo_fn_sigmoid()
    # demo_one_chemo_fn_linear()
    # demo_pop_chemo_fn_gaussian()

    # demo_pop_chemo_fn_saddle()

    # f6()


if __name__ == "__main__":
    main()
