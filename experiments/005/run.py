import json
from pathlib import Path

import numpy as np

if __package__:
    from .. import analyses, configs, helper
else:
    import sys

    project_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(project_root))
    from utils import analyses, configs, helper, experiments, graphics

path = Path(__file__).resolve().parent / 'artifacts/'

FN_MOTOR_CONFIG = configs.FitzhughNagumo(tau_v=0.0025, tau_w=0.25, m=3, k=12,
                                         w0=-0.2, perturb=False)
LIF_MOTOR_CONFIG = configs.LeakyIntegrateFire(k1=7, k2=25, )

LIN_ENV_CONFIG = configs.Linear(r_um=100, s_max=1)
QUAD_ENV_CONFIG = configs.Quadratic(r_um=100, s_max=1)
SIG_ENV_CONFIG = configs.Sigmoid(r_um=100, s_max=1, k=1, k_attractant=0.3)
GS_ENV_CONFIG = configs.Gaussian(r_um=100, s_max=1, width=0.3)
SAD_ENV_CONFIG = configs.Saddle(r_um=100, s_max=1, k=0.5)

HP_ENV_CONFIG = configs.Hotpot(r_um=100, s_max=1, k=1, k_attractant=0.3)

TIME_CONFIG = configs.TimeConfig(t=200, dt=0.001, unit='s')

# INTERFACE
IF_CONFIG = configs.InterfaceConfig(random_c0=True, speed_um_per_s=20, angle_rad_per_s=20, random_hd_sign=True)
GD_IF_CONFIG = configs.GdInterfaceConfig(random_c0=True)

GD_OPTIMIZER_CONFIG = configs.GradientDescent(lr=1000, d_step=1e-3)


def f1(m_cfg, e_cfg, t_cfg, v):
    """Bacteria optimizer/ Pop chemotaxis"""
    p_cfg = configs.PopulationConfig(n=100)
    b_cfg = configs.BacteriaConfig(c=1, n=6, i_st=0.5)
    if_cfg = configs.InterfaceConfig(random_c0=True, speed_um_per_s=v, angle_rad_per_s=20, random_hd_sign=True)

    time, env, data = experiments.run_pop_chemotaxis(
        p_cfg,
        b_cfg,
        m_cfg,
        e_cfg,
        t_cfg,
        if_cfg
    )

    fig, fig_env = analyses.plot_pop_chemotaxis(time, env, data, colorscheme=1)
    fig.show()
    fig_env.show()


def f2():
    """Gradient descent optimizer/ Pop chemotaxis"""
    e_cfg = SIG_ENV_CONFIG
    m_cfg = None
    p_cfg = configs.PopulationConfig(n=100)
    b_cfg = GD_OPTIMIZER_CONFIG
    if_cfg = GD_IF_CONFIG
    t_cfg = configs.TimeConfig(t=5000, dt=0.001, unit='s', dt_record=0.1)

    time, env, data = experiments.run_pop_chemotaxis(
        p_cfg,
        b_cfg,
        m_cfg,
        e_cfg,
        t_cfg,
        if_cfg
    )

    fig, fig_env = analyses.plot_pop_chemotaxis(time, env, data, colorscheme=1)
    fig.show()
    fig_env.show()


def f3():
    """Check if slow speed reaches plateau"""
    t_cfg = configs.TimeConfig(t=5000, dt=0.001, unit='s', dt_record=1)
    # e_cfgs = [GS_ENV_CONFIG, SIG_ENV_CONFIG, QUAD_ENV_CONFIG, HP_ENV_CONFIG, SAD_ENV_CONFIG]
    e_cfgs = [SIG_ENV_CONFIG]
    for e_cfg in e_cfgs:
        f1(FN_MOTOR_CONFIG, e_cfg, t_cfg, v=5)


def f4():
    """Check if fast speed reaches plateau"""
    t_cfg = configs.TimeConfig(t=200, dt=0.001, unit='s', dt_record=0.1)
    e_cfg = GS_ENV_CONFIG
    f1(FN_MOTOR_CONFIG, e_cfg, t_cfg, v=100)


def f6():
    """Plot Performance over speed."""
    # speed = [25]
    speed = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50]
    e1_cfg = configs.Linear(r_um=100, s_max=1)
    e2_cfg = configs.Gaussian(r_um=100, s_max=1, width=0.3)
    e3_cfg = configs.Sigmoid(r_um=100, s_max=1, k=1, k_attractant=0.3)
    # e4_cfg = configs.Saddle(r_um=100, s_max=1, k=0.5)
    e5_cfg = configs.Quadratic(r_um=100, s_max=1)
    e6_cfg = configs.Hotpot(r_um=100, s_max=1, k=1, k_attractant=0.3)

    e_configs = [e1_cfg, e2_cfg, e3_cfg, e5_cfg, e6_cfg]
    # e_configs = [e1_cfg, e2_cfg, e3_cfg, e4_cfg, e5_cfg, e6_cfg]
    labels = helper.get_labels(e_configs)

    n_runs = len(e_configs) * len(speed)
    counter = 0

    p_cfg = configs.PopulationConfig(n=100)
    b_cfg = configs.BacteriaConfig(c=1, n=6, i_st=0.5)
    m_cfg = FN_MOTOR_CONFIG
    duration_s = 200
    slow_duration_by_env = {
        configs.Linear: 1000,
        configs.Gaussian: 300,
        configs.Sigmoid: 5000,
        configs.Quadratic: 800,
        configs.Saddle: 800,
        configs.Hotpot: 200,
    }
    dur_s_slow = [slow_duration_by_env[type(e_cfg)] for e_cfg in e_configs]

    sd = np.zeros((len(e_configs), len(speed)), dtype=float)
    plateau = np.zeros_like(sd, dtype=float)
    rate = np.zeros_like(sd, dtype=float)

    for i, e_cfg in enumerate(e_configs):
        for j, spd in enumerate(speed):
            counter += 1
            if_cfg = configs.InterfaceConfig(random_c0=True, speed_um_per_s=spd, angle_rad_per_s=20,
                                             random_hd_sign=True)
            t = dur_s_slow[i] if spd <= 5 else duration_s
            t_cfg = configs.TimeConfig(t=t, dt=0.001, unit='s')
            time, _, data = experiments.run_pop_chemotaxis(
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

    results_path = path / 'f6.json'
    path.mkdir(parents=True, exist_ok=True)
    results = {
        'duration_s': duration_s,
        'dur_s_slow': dur_s_slow,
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
    plot(results_path.stem, color=0, x_name='speed')


def plot(json_name, color, x_name):
    results_path = path / f'{json_name}.json'
    fig = graphics.plot_speeds(results_path, color=color, x_name=x_name)

    helper.save_figure(fig, json_name, path)
    fig.show()

def f7():
    """Plot performance over i_st"""
    i_st = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    i_st = [0.1, 0.3, 0.5, 0.7, 0.9]
    e1_cfg = configs.Linear(r_um=100, s_max=1)
    e2_cfg = configs.Gaussian(r_um=100, s_max=1, width=0.3)
    e3_cfg = configs.Sigmoid(r_um=100, s_max=1, k=1, k_attractant=0.3)
    # e4_cfg = configs.Saddle(r_um=100, s_max=1, k=0.5)
    e5_cfg = configs.Quadratic(r_um=100, s_max=1)
    e6_cfg = configs.Hotpot(r_um=100, s_max=1, k=1, k_attractant=0.3)

    e_configs = [e1_cfg, e2_cfg, e3_cfg, e5_cfg, e6_cfg]
    # e_configs = [e1_cfg, e2_cfg, e3_cfg, e4_cfg, e5_cfg, e6_cfg]
    labels = helper.get_labels(e_configs)

    n_runs = len(e_configs) * len(i_st)
    counter = 0

    p_cfg = configs.PopulationConfig(n=100)
    if_cfg = configs.InterfaceConfig(random_c0=True, speed_um_per_s=25, angle_rad_per_s=20,
                                     random_hd_sign=True)
    m_cfg = FN_MOTOR_CONFIG
    duration_s = 200
    slow_duration_by_env = {
        configs.Linear: 1000,
        configs.Gaussian: 300,
        configs.Sigmoid: 5000,
        configs.Quadratic: 800,
        configs.Saddle: 800,
        configs.Hotpot: 200,
    }
    dur_s_slow = [slow_duration_by_env[type(e_cfg)] for e_cfg in e_configs]

    sd = np.zeros((len(e_configs), len(i_st)), dtype=float)
    plateau = np.zeros_like(sd, dtype=float)
    rate = np.zeros_like(sd, dtype=float)

    for i, e_cfg in enumerate(e_configs):
        for j, ist in enumerate(i_st):
            counter += 1

            b_cfg = configs.BacteriaConfig(c=1, n=6, i_st=ist)
            t = 200
            # t = dur_s_slow[i] if ist <= 5 else duration_s
            t_cfg = configs.TimeConfig(t=t, dt=0.001, unit='s')
            time, _, data = experiments.run_pop_chemotaxis(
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

    results_path = path / 'f7.json'
    path.mkdir(parents=True, exist_ok=True)
    results = {
        'duration_s': duration_s,
        'dur_s_slow': dur_s_slow,
        'population_size': p_cfg.n,
        'speeds_um_per_s': i_st,
        'labels': labels,
        'sd': sd.tolist(),
        'plateau': plateau.tolist(),
        'rate': rate.tolist(),
    }
    results_path.write_text(
        json.dumps(results, indent=2) + '\n',
        encoding='utf-8',
    )
    plot(results_path.stem, color=0, x_name='speed')

def f8():
    """Plot Gradient descent on the landscapes, """



def main():
    # f1(GD_OPTIMIZER_CONFIG, SIG_ENV_CONFIG, v=40)
    f2()
    # f3()
    # f4()
    # f6()
    # f7()
    # plot(json_name='f7', color=0, x_name='i_st')


if __name__ == '__main__':
    main()
