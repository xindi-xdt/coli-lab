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

LIN_ENV_CONFIG = configs.Linear(r_um=100, s_max=1)
QUAD_ENV_CONFIG = configs.Quadratic(r_um=100, s_max=1)
SIG_ENV_CONFIG = configs.Sigmoid(r_um=100, s_max=1, k=1, k_attractant=0.3)
GS_ENV_CONFIG = configs.Gaussian(r_um=100, s_max=1, k=0.3)
SAD_ENV_CONFIG = configs.Saddle(r_um=100, s_max=1, k=0.5)

HP_ENV_CONFIG = configs.Hotpot(r_um=100, s_max=1, k=1, k_attractant=0.3)


TIME_CONFIG = configs.TimeConfig(t=200, dt=0.001, unit='s')


def f5():
    """Plot 100 bacteria attractant."""
    # speed = [1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 100]
    speed = [1, 5, 20, 50, 80, 100]
    # speed = [1, 50, 100]

    e1_cfg = configs.Sigmoid(r_um=100, s_max=1, k=1, k_attractant=0.3)
    e2_cfg = configs.Linear(r_um=100, s_max=1)
    e3_cfg = configs.Gaussian(r_um=100, s_max=1, k=0.3)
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
            if_cfg = configs.InterfaceConfig(random=True, speed_um_per_s=spd, angle_rad_per_s=20)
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
    speed = [1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 100]
    # speed = [1]
    # speed = [1, 50, 100]

    e1_cfg = configs.Sigmoid(r_um=100, s_max=1, k=1, k_attractant=0.3)
    e2_cfg = configs.Linear(r_um=100, s_max=1)
    e3_cfg = configs.Gaussian(r_um=100, s_max=1, k=0.3)
    e4_cfg = configs.Saddle(r_um=100, s_max=1, k=0.5)
    e5_cfg = configs.Quadratic(r_um=100, s_max=1)
    e_configs = [e1_cfg, e2_cfg, e3_cfg, e4_cfg, e5_cfg]
    # e_configs = [e1_cfg, e5_cfg]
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
            if_cfg = configs.InterfaceConfig(random=True, speed_um_per_s=spd, angle_rad_per_s=20)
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

    fig = graphics.plot_speeds(results_path)
    helper.save_figure(fig, 'f6', path)
    fig.show()


def plot_one_chem(m_cfg, e_cfg, if_cfg):
    """Plot single bacteria chemotaxis trace"""
    b_cfg = configs.BacteriaConfig(c=1, n=6, i_st=0.3)

    fig_2d, fig_skim = analyses.chemotaxis(b_cfg, m_cfg=m_cfg, e_cfg=e_cfg, t_cfg=TIME_CONFIG, if_cfg=if_cfg)
    fig_2d.show()
    fig_skim.show()

# TODO: pop hotpot



def main():
    # f6()
    spd=50
    if_cfg = configs.InterfaceConfig(random=False, speed_um_per_s=spd, angle_rad_per_s=20)
    plot_one_chem(FN_MOTOR_CONFIG, HP_ENV_CONFIG, if_cfg)

if __name__ == '__main__':
    main()
