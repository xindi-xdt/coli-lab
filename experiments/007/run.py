# Run gradient descent

import json
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt

if not __package__:
    import sys

    project_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(project_root))

from utils import analysis, configs, experiments, graphics, helper

plot_path = Path(__file__).resolve().parent / 'artifacts/'
data_path = Path(__file__).resolve().parent / 'data/'

LIN_ENV_CONFIG = configs.Linear(r_um=100, s_max=1)
QUAD_ENV_CONFIG = configs.Quadratic(r_um=100, s_max=1)
GD_IF_CONFIG = configs.GdInterfaceConfig(random_c0=False)
R_CFG = configs.RecordConfig(dt=0.001, metric=None)




def f1(lr):
    e_cfg = QUAD_ENV_CONFIG
    m_cfg = None
    p_cfg = configs.PopulationConfig(n=1)
    if_cfg = GD_IF_CONFIG
    t_cfg = configs.TimeConfig(t=20, dt=0.001, unit='s')
    o_cfg = configs.GradientDescent(lr=lr, d_step=1e-3)
    r_cfg = R_CFG

    figs = analysis.chemotaxis(p_cfg, o_cfg, m_cfg, e_cfg, t_cfg, if_cfg, r_cfg)
    for key in figs:
        figs[key].show()

def f2(e_cfg):
    lr = 1000
    # e_cfg = QUAD_ENV_CONFIG
    m_cfg = None
    p_cfg = configs.PopulationConfig(n=1)
    if_cfg = GD_IF_CONFIG
    t_cfg = configs.TimeConfig(t=20, dt=0.001, unit='s')
    o_cfg = configs.GradientDescent(lr=lr, d_step=1e-3)
    r_cfg = R_CFG

    figs = analysis.chemotaxis(p_cfg, o_cfg, m_cfg, e_cfg, t_cfg, if_cfg, r_cfg)
    for key in figs:
        figs[key].show()

if __name__ == '__main__':
    for e_cfg in [LIN_ENV_CONFIG, QUAD_ENV_CONFIG]:
        f2(e_cfg)