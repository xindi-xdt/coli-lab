# Tuning bacteria model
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
LIF_MOTOR_CONFIG = configs.LeakyIntegrateFire(k1=7, k2=25,)

LIN_ENV_CONFIG = configs.Linear(r_um=100, s_max=1)
QUAD_ENV_CONFIG = configs.Quadratic(r_um=100, s_max=1)
SIG_ENV_CONFIG = configs.Sigmoid(r_um=100, s_max=1, k=1, k_attractant=0.3)
GS_ENV_CONFIG = configs.Gaussian(r_um=100, s_max=1, width=0.3)
SAD_ENV_CONFIG = configs.Saddle(r_um=100, s_max=1, k=0.5)

HP_ENV_CONFIG = configs.Hotpot(r_um=100, s_max=1, k=1, k_attractant=0.3)


TIME_CONFIG = configs.TimeConfig(t=200, dt=0.001, unit='s')

IF_CONFIG = configs.InterfaceConfig(random_c0=True, speed_um_per_s=20, angle_rad_per_s=20, random_hd_sign=True)



def plot_pop_chem(m_cfg, e_cfg, v):
    """Plot 100 bacteria attractant."""
    p_cfg = configs.PopulationConfig(n=100)
    b_cfg = configs.BacteriaConfig(c=1, n=6, i_st=0.3)
    if_cfg = configs.InterfaceConfig(random_c0=True, speed_um_per_s=v, angle_rad_per_s=20, random_hd_sign=True)
    t_cfg = configs.TimeConfig(t=200, dt=0.001, unit='s')

    time, env, data = experiments.run_pop_chemotaxis(
        p_cfg,
        b_cfg,
        m_cfg,
        e_cfg,
        t_cfg,
        if_cfg
    )

    fig, fig_env = graphics.plot_pop_chemotaxis(time, env, data)
    fig.show()
    fig_env.show()


def f5():
    """Plot 100 bacteria attractant."""
    speed = [1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 75, 100]
    # speed = [1, 5, 20, 50, 80, 100]
    # speed = [1, 50, 100]

    e1_cfg = configs.Sigmoid(r_um=100, s_max=1, k=1, k_attractant=0.3)
    e2_cfg = configs.Linear(r_um=100, s_max=1)
    e3_cfg = configs.Gaussian(r_um=100, s_max=1, width=0.3)
    e4_cfg = configs.Saddle(r_um=100, s_max=1, k=0.5)
    e5_cfg = configs.Quadratic(r_um=100, s_max=1)
    e_configs = [e1_cfg, e2_cfg, e3_cfg, e5_cfg]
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


    n_runs = len(e_configs) * len(speed)
    counter = 0

    p_cfg = configs.PopulationConfig(n=100)
    b_cfg = configs.BacteriaConfig(c=1, n=6, i_st=0.5)
    m_cfg = FN_MOTOR_CONFIG
    t_cfg = configs.TimeConfig(t=200, dt=0.001, unit='s')

    sd = np.zeros((len(e_configs), len(speed)), dtype=float)
    plateau = np.zeros_like(sd, dtype=float)
    rate = np.zeros_like(sd, dtype=float)

    for i, e_cfg in enumerate(e_configs):
        for j, spd in enumerate(speed):
            counter += 1
            if_cfg = configs.InterfaceConfig(random_c0=True, speed_um_per_s=spd, angle_rad_per_s=20, random_hd_sign=True)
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

    fig = graphics.plot_speeds(results_path)
    helper.save_figure(fig, 'f5', path)
    fig.show()


def f6():
    """Plot 100 bacteria attractant."""
    speed = [1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 90, 100]
    # speed = [1]
    # speed = [1, 100]
    e1_cfg = configs.Linear(r_um=100, s_max=1)
    e2_cfg = configs.Gaussian(r_um=100, s_max=1, width=0.3)
    e3_cfg = configs.Sigmoid(r_um=100, s_max=1, k=1, k_attractant=0.3)
    e4_cfg = configs.Saddle(r_um=100, s_max=1, k=0.5)
    e5_cfg = configs.Quadratic(r_um=100, s_max=1)
    e6_cfg = configs.Hotpot(r_um=100, s_max=1, k=1, k_attractant=0.3)

    # e_configs = [e1_cfg, e2_cfg, e3_cfg]
    e_configs = [e4_cfg, e5_cfg, e6_cfg]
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


    n_runs = len(e_configs) * len(speed)
    counter = 0

    p_cfg = configs.PopulationConfig(n=100)
    b_cfg = configs.BacteriaConfig(c=1, n=6, i_st=0.5)
    m_cfg = FN_MOTOR_CONFIG
    t_cfg = configs.TimeConfig(t=200, dt=0.001, unit='s')

    sd = np.zeros((len(e_configs), len(speed)), dtype=float)
    plateau = np.zeros_like(sd, dtype=float)
    rate = np.zeros_like(sd, dtype=float)

    for i, e_cfg in enumerate(e_configs):
        for j, spd in enumerate(speed):
            counter += 1
            if_cfg = configs.InterfaceConfig(random_c0=True, speed_um_per_s=spd, angle_rad_per_s=20, random_hd_sign=True)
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
    plot(results_path, color=0)

def plot(json_name, color):
    results_path = path / f'{json_name}.json'
    fig = graphics.plot_speeds(results_path, color=color)
    helper.save_figure(fig, json_name, path)
    fig.show()


def plot_one_chem(m_cfg, e_cfg, if_cfg, i_st):
    """Plot single bacteria chemotaxis trace"""
    b_cfg = configs.BacteriaConfig(c=1, n=6, i_st=i_st)

    fig_2d, fig_skim = analyses.chemotaxis(b_cfg, m_cfg=m_cfg, e_cfg=e_cfg, t_cfg=TIME_CONFIG, if_cfg=if_cfg)
    fig_2d.show()
    fig_skim.show()

def f7(m_cfg, e_cfg, v):
    """Plot 100 bacteria attractant."""
    p_cfg = configs.PopulationConfig(n=1)
    b_cfg = configs.BacteriaConfig(c=1, n=6, i_st=0.5)
    if_cfg = configs.InterfaceConfig(random_c0=True, speed_um_per_s=v, angle_rad_per_s=20, random_hd_sign=True)
    t_cfg = configs.TimeConfig(t=200, dt=0.001, unit='s')

    time, env, data = experiments.run_pop_chemotaxis(
        p_cfg,
        b_cfg,
        m_cfg,
        e_cfg,
        t_cfg,
        if_cfg
    )

    fig, fig_env = graphics.plot_pop_chemotaxis(time, env, data, colorscheme=0)
    fig.show()
    fig_env.show()



def main():
    # f6()
    # json_name = 'f6_batch1'
    # plot(json_name, color=0)
    # spd=10

    # if_cfg = configs.InterfaceConfig(random_c0=False, speed_um_per_s=20, angle_rad_per_s=20, random_hd_sign=True)
    # for i in [0.2, 0.6]:
    #     plot_one_chem(FN_MOTOR_CONFIG, SIG_ENV_CONFIG, if_cfg, i_st=i)

    f7(FN_MOTOR_CONFIG, GS_ENV_CONFIG, v=30)


if __name__ == '__main__':
    main()
