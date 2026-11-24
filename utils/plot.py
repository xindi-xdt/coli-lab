import matplotlib.pyplot as plt
import numpy as np

from models.my_models.utils import configs, helper


def hill(s, k, n):
    return 1 / (1 + (s / k) ** n)


def plot_stuff(x, data, plot_cfg, ax):
    positions = plot_cfg.positions
    for p in positions:
        ax[p].plot(x[p], data[p], label=plot_cfg.labels[p])
    ax.plot()
    return ax


def plot_confidence_interval(pop_data, plot_cfg):
    pass


def plot_hill(bac_cfg):
    """Plots the hill curve 1/(1+(S/K)**n)"""
    a_st = bac_cfg.i_st
    # c_per_min = 1
    n = 6
    t = 2
    t_cfg = configs.TimeConfig(t=t, dt=0.001, unit='s')
    steps, s = helper.get_timestep(t_cfg)

    fig, ax = plt.subplots(figsize=(6, 6))
    ks = [0.1, 0.5, 1]

    for idx, k in enumerate(ks):
        i = hill(s, k, n)
        ax.plot(s, i, label=f"K={k}")
        y = hill(k, k, n)
        ax.scatter(k, y)
        if idx == len(ks) - 1:
            ax.hlines(y, xmin=0, xmax=k, colors='grey', linestyles='--')
        ax.vlines(k, ymin=0, ymax=0.5, colors='grey', linestyles='--')

    ax.grid(alpha=0.2)
    ax.set_xlim(0, 2)
    ax.set_ylim(0, 1.1)

    ax.set_xticks(ks, [fr'$K_{{{idx}}}$' for idx in range(len(ks))])
    itv = 1
    x_labels = np.linspace(0, t, int((t / itv) + 1))
    ax.set_xticks(x_labels, [str(x_label) for x_label in x_labels], minor=True)
    # ax.set_xticks([2, 2.5, 3], ['2', '2.5', '3'])
    ax.set_yticks([0, 0.5, 1], ['0', '0.5', '1'])

    ax.set(xlabel='S', ylabel='i', title=r'Hill Curve: S inhibits i')
    ax.legend()
    plt.show()


def main():
    bacteria_config = configs.BacteriaConfig(S_0=-1, a_st=0.5)

    plot_hill(bacteria_config)


if __name__ == "__main__":
    main()
