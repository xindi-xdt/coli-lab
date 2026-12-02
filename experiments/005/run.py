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
GS_ENV_CONFIG = configs.Gaussian(r_um=100, s_max=1, k=0.3)
SAD_ENV_CONFIG = configs.Saddle(r_um=100, s_max=1, k=0.5)

HP_ENV_CONFIG = configs.Hotpot(r_um=100, s_max=1, k=1, k_attractant=0.3)


TIME_CONFIG = configs.TimeConfig(t=200, dt=0.001, unit='s')

IF_CONFIG = configs.InterfaceConfig(random_c0=True, speed_um_per_s=20, angle_rad_per_s=20, random_hd_sign=True)
GD_IF_CONFIG = configs.GdInterfaceConfig(random_c0=True)

GD_OPTIMIZER_CONFIG = configs.GradientDescent(lr=1000, d_step=1e-3)




def f1(m_cfg, e_cfg, v):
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

    fig, fig_env = analyses.plot_pop_chemotaxis(time, env, data, colorscheme=1)
    fig.show()
    fig_env.show()


def f2():
    e_cfg = SIG_ENV_CONFIG
    m_cfg = None
    p_cfg = configs.PopulationConfig(n=100)
    b_cfg = GD_OPTIMIZER_CONFIG
    if_cfg = GD_IF_CONFIG
    t_cfg = configs.TimeConfig(t=200, dt=0.001, unit='s')

    time, env, data = experiments.run_pop_chemotaxis2(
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

def main():
    # f1(GD_OPTIMIZER_CONFIG, SIG_ENV_CONFIG, v=40)
    f2()

if __name__ == '__main__':
    main()