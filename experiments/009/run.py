# 2026/12/15
# Video on chemotaxis, sig env -- why is it spiking synchronously?
# Because initialize at steady state, no noise. Most are not affected by gradient, thus fire at the same time.
from pathlib import Path

if not __package__:
    import sys

    project_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(project_root))

from utils import configs, experiments, video

plot_path = Path(__file__).resolve().parent / 'artifacts/'
data_path = Path(__file__).resolve().parent / 'data/'

P_CFG = configs.PopulationConfig(n=100)
B_CFG = configs.BacteriaConfig(c=1, n=6, i_st=0.5)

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

R_CFG = configs.RecordConfig(metric=None, dt=0.001)


def chemotaxis_video():
    p_cfg = configs.PopulationConfig(n=100)
    b_cfg = configs.BacteriaConfig(c=1, n=6, i_st=0.5)
    m_cfg = FN_MOTOR_CONFIG
    e_cfg = SIG_ENV_CONFIG
    t_cfg = configs.TimeConfig(t=50, dt=0.001, unit='s')

    if_cfg = configs.InterfaceConfig(random_c0=True, speed_um_per_s=5, angle_rad_per_s=20, random_hd_sign=True)
    r_cfg = configs.RecordConfig(metric=None, dt=0.001)

    time, env, data = experiments.run_chemotaxis(
        p_cfg,
        b_cfg,
        m_cfg,
        e_cfg,
        t_cfg,
        if_cfg,
        r_cfg
    )
    return video.chemotaxis(time, env, data, output_dir=plot_path)


if __name__ == '__main__':
    print(chemotaxis_video())
