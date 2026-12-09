# 8/12/2026
# 1. Run bootstrap sampling
# 2. Think about what to do next, maybe autocorrelation time.

import json
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt

if __package__:
    from .. import analyses, configs, helper
else:
    import sys

    project_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(project_root))
    from utils import analyses, configs, helper, experiments, graphics

plot_path = Path(__file__).resolve().parent / 'artifacts/'
data_path = Path(__file__).resolve().parent / 'data/'

P_CFG = configs.PopulationConfig(n=100)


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

R_CFG = configs.RecordConfig(metric=None)

def f0(m_cfg, e_cfg, t_cfg, v):
    """Bacteria optimizer/ Pop chemotaxis"""
    p_cfg = configs.PopulationConfig(n=100)
    b_cfg = configs.BacteriaConfig(c=1, n=6, i_st=0.5)
    if_cfg = configs.InterfaceConfig(random_c0=True, speed_um_per_s=v, angle_rad_per_s=20, random_hd_sign=True)
    r_cfg = configs.RecordConfig(metric=None)

    time, env, data = experiments.run_pop_chemotaxis(
        p_cfg,
        b_cfg,
        m_cfg,
        e_cfg,
        t_cfg,
        if_cfg,
        r_cfg
    )
    fig, fig_env = graphics.plot_pop_chemotaxis(time, env, data)
    fig.show()
    fig_env.show()
    # Plot the first 60 s
    vid = graphics.rec_pop_chemotaxis(time, env, data)
    return time, env, data
    # data: s, c, cw.

def f1():
    """
    Run bootstrap sampling.
    Run population chemotaxis, sample size=100.
    Save the per-bacterium changes in f1_dif.json.
    Run bootstrap sampling,
    for i in range(10000):
        sample with replacement from the existing data

    Saves f1_dif.json
    :return:
    """
    # Population chemotaxis
    _, _, data = f0(FN_MOTOR_CONFIG, GS_ENV_CONFIG, TIME_CONFIG, v=25)
    s_start = data['s'][0]
    s_end = data['s'][-1]
    dif = s_end - s_start
    data_path.mkdir(parents=True, exist_ok=True)
    (data_path / 'f1_dif.json').write_text(
        json.dumps(dif.tolist(), indent=2) + '\n',
        encoding='utf-8',
    )

def plot_sample():
    """
    Saves f1_dif.png
    :return:
    """
    dif_path = data_path / 'f1_dif.json'
    dif = np.asarray(json.loads(dif_path.read_text(encoding='utf-8')))
    mean = np.mean(dif)
    median = np.median(dif)

    fig, ax = plt.subplots()
    ax.hist(dif,
            bins=20,
            range=(-1, 1),
            )
    ax.axvline(mean, color='red', label='mean')
    ax.axvline(median, color='blue', label='median')
    ax.legend()
    ax.set(xlabel=r'$\triangle S$', ylabel='count', title=r'$\triangle S = S(t=200)-S(t=0)$')
    fig.tight_layout()
    n = dif.shape[0]

    print(f'Median={median:.2f}, stdev={np.std(dif):.2f}, mean={mean:.2f}, n={n}')
    fig.show()
    plt.savefig(str(plot_path / 'f1_dif.png'))


def f2():
    """
    Plots bootstrap
    Saves f2_bootstrap.json, f2_bootstrap.png
    :return:
    """
    dif_path = data_path / 'f1_dif.json'
    dif = np.asarray(json.loads(dif_path.read_text(encoding='utf-8')))
    n = dif.shape[0]

    # Bootstrap sampling
    rng = np.random.default_rng(0)
    B = 10_000
    # Both median and mean are evaluated
    boot_means = np.empty(B)
    boot_medians = np.empty(B)
    for b in range(B):
        sample = dif[rng.integers(0, n, size=n)]
        boot_means[b] = sample.mean()
        boot_medians[b] = np.median(sample)

    boot_means_se = boot_means.std(ddof=1)
    boot_medians_se = boot_medians.std(ddof=1)
    boot_means_ci = np.percentile(boot_means, [2.5, 97.5])
    boot_medians_ci = np.percentile(boot_medians, [2.5, 97.5])

    results = {
        'boot_means_se': float(boot_means_se),
        'boot_means_ci_95': boot_means_ci.tolist(),
        'boot_medians_se': float(boot_medians_se),
        'boot_medians_ci_95': boot_medians_ci.tolist(),
    }
    (data_path / 'f2_bootstrap.json').write_text(
        json.dumps(results, indent=2) + '\n',
        encoding='utf-8',
    )

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].hist(boot_means, bins=50, range=(-1, 1))
    ax[1].hist(boot_medians, bins=50, range=(-1, 1))
    ax[0].axvspan(*boot_means_ci, color='tab:orange', alpha=0.3, label='95% CI')
    ax[1].axvspan(*boot_medians_ci, color='tab:orange', alpha=0.3, label='95% CI')

    ax[0].set(xlabel='mean', ylabel='count', title='Mean')
    ax[1].set(xlabel='median', ylabel='count', title='Median')
    ax[0].legend()
    ax[1].legend()

    print(f'Mean sampling distribution: mean={boot_means.mean()}, ci={boot_means_ci}\n'
          f'Median sampling distribution: mean={boot_medians.mean()}, ci={boot_medians_ci}')
    fig.show()
    plt.savefig(str(plot_path / 'f2_bootstrap.png'))

def f3():
    """
    Plot v=5, v=25 gaussian case, autocorrelation time proof of concept
    :return:
    """
    f0(FN_MOTOR_CONFIG, SIG_ENV_CONFIG, TIME_CONFIG, v=25)
    f0(FN_MOTOR_CONFIG, SIG_ENV_CONFIG, TIME_CONFIG, v=5)
    # f0(FN_MOTOR_CONFIG, SIG_ENV_CONFIG, TIME_CONFIG, v=5)


def f4():
    """
    Chemotaxis on AIF neuron
    :return:
    """
    t_cfg = configs.TimeConfig(t=100, dt=0.001, unit='s')
    if_cfg = configs.InterfaceConfig(random_c0=False, speed_um_per_s=10, angle_rad_per_s=20, random_hd_sign=True)

    n_cfg = configs.AdaptiveIntegrateFire()
    time, env, data = experiments.run_opt(n_cfg, None, GS_ENV_CONFIG, t_cfg, if_cfg)
    fig, fig_env = graphics.plot_pop_chemotaxis(time, env, data)

    fig.show()
    fig_env.show()


if __name__ == '__main__':
    # f0(FN_MOTOR_CONFIG, GS_ENV_CONFIG, TIME_CONFIG, v=25)
    # plot_sample()
    # f1()
    # f2()
    f4()


