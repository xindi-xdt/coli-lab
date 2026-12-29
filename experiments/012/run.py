"""Compare population transport under logarithmic and linear integral control."""

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

experiment_dir = Path(__file__).resolve().parent
data_path = experiment_dir / "data"
plot_path = experiment_dir / "artifacts"

if not __package__:
    sys.path.insert(0, str(experiment_dir.parents[1]))

from utils import configs, environment, helper, interface
from utils import drift_diffusion as dd


CLOCK = configs.TimeConfig(t=100, dt=0.001, unit='s')
FIELD = configs.Linear(r_um=1500, s_max=15)
MOTION = configs.InterfaceConfig(random_c0=False, speed_um_per_s=20, random_hd_sign=True,
                                 noise=True, noise_sd=0.1)
CONTROLLERS = {'AIF1': configs.AIF1(N=1000), 'AIF2': configs.AIF2(N=1000)}
LONG_CLOCK = replace(CLOCK, t=3000)
RECORD_INTERVAL = 10
POOL_START = 2900
TEST_SEED = 1


def run_label(speed):
    return f'{FIELD.r_um:g}um_{speed:g}um_s'


def slope():
    return environment.Slope(r_um=FIELD.r_um, s_max=FIELD.s_max)


def long_label():
    return f'{run_label(MOTION.speed_um_per_s)}_{LONG_CLOCK.t:g}s'


def simulate_equilibrium(name):
    """Extend the held-out trajectory without fitting any new parameters."""
    env = slope()
    x0 = env.midpoint
    sim = interface.Interface1D(env, CONTROLLERS[name], MOTION, LONG_CLOCK,
                                seed=TEST_SEED, x0=x0)
    time, positions, hits = dd.record_positions(
        sim, LONG_CLOCK.t, interval=RECORD_INTERVAL, return_wall_hits=True)
    data_path.mkdir(exist_ok=True)
    np.savez_compressed(data_path / f'positions_{name}_{long_label()}.npz',
                        time=time, positions=positions, wall_hits=hits, seed=TEST_SEED,
                        length=env.r_um, s_max=env.s_max, speed=MOTION.speed_um_per_s,
                        x0=x0, dt=LONG_CLOCK.dt, interval=RECORD_INTERVAL)


def simulate(if_cfg=MOTION):
    """Start both populations at the midpoint with paired seeds across controllers."""
    env = slope()
    x0 = env.midpoint
    samples = {}
    for name, cfg in CONTROLLERS.items():
        for seed, split in enumerate(('train', 'test')):
            sim = interface.Interface1D(env, cfg, if_cfg, CLOCK, seed=seed, x0=x0)
            time, x, hit = dd.record_positions(sim, CLOCK.t, return_wall_hits=True)
            samples[f'{name}_{split}'] = x
            samples[f'{name}_{split}_wall_hits'] = hit

    label = run_label(if_cfg.speed_um_per_s)
    data_path.mkdir(exist_ok=True)
    np.savez_compressed(data_path / f'positions_{label}.npz', time=time, length=env.r_um,
                        x0=x0, s_max=env.s_max, speed=if_cfg.speed_um_per_s, **samples)
    configs.save_configs(data_path / f'configs_{label}.json', clock=CLOCK, field=FIELD,
                         motion=if_cfg, **CONTROLLERS)


def fit_models(time, edges, train, test, speed):
    """Fit spatial CDFs on seed 0 and score predictions on seed 1."""
    x0 = train[0, 0]
    observed = dd.empirical_masses(train, edges)
    validation = dd.empirical_masses(test, edges)
    # For S proportional to x, normalize the log gradient at the starting point.
    # There is no x=0 evaluation because only interior faces carry flux.
    log_profile = x0 / edges[1:-1]
    profiles = {'constant': 1.0, 'log': log_profile, 'capped_log': log_profile, 'zero': 0.0}
    scores, predictions, equilibria = {}, {}, {}
    for model, profile in profiles.items():
        limit = speed if model == 'capped_log' else None
        v, D = dd.fit_transport(time, edges, observed, x0=x0, profile=profile, initial_v=0.1,
                                zero_drift=model == 'zero', speed_limit=limit)
        velocity = dd.drift_velocity(v, profile, limit)
        mass = dd.cell_masses(time, edges, velocity, D, x0=x0)
        scores[model] = dict(v_mid_um_s=v, D_um2_s=D,
                             test_W1_um=dd.transport_error(edges, mass, validation))
        predictions[model] = mass
        equilibria[model] = dd.equilibrium_masses(edges, velocity, D)
    return scores, predictions, equilibria


def plot_controller(title, time, edges, x, predictions, equilibria, s_max):
    """Use the 009 panel layout with snapshots and units for this experiment."""
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(12, 8.5), layout='constrained')
    grid = fig.add_gridspec(2, 2)
    mean, spread = [fig.add_subplot(grid[0, i]) for i in range(2)]
    snapshots = grid[1, 0].subgridspec(2, 2)
    late = fig.add_subplot(grid[1, 1])
    fig.suptitle(title, fontsize=16, weight='bold', color='#192f40')

    blue = '#087ba3'
    styles = [('constant', 'Constant drift', '#15293f', '-'),
              ('log', 'Log-gradient drift', '#cf5212', '--')]
    centers = (edges[:-1] + edges[1:]) / 2
    gradient = s_max / edges[-1]
    mean.scatter(time, x.mean(axis=1) * gradient, color=blue, s=14, label='Simulation')
    spread.scatter(time, x.var(axis=1), color=blue, s=14)
    for key, label, color, style in styles:
        mass = predictions[key]
        mu = mass @ centers
        var = mass @ centers**2 - mu**2
        var[0] = 0  # The midpoint falls between the two central grid cells.
        mean.plot(time, mu * gradient, style, color=color, label=label)
        spread.plot(time, var, style, color=color)
    mean.set(title='A   Mean concentration', ylabel='Mean S')
    mean.legend(loc='best', frameon=False, fontsize=9)
    spread.set(title='B   Population spread', ylabel='Position variance (µm²)')
    for ax in [mean, spread]:
        ax.set(xlabel='Time (s)', xlim=(-1, time[-1] + 1))

    def histogram(ax, sample, models, group):
        bins = edges[::group]
        counts = np.histogram(sample, bins)[0]
        ax.stairs(counts / sample.size, bins, color=blue, fill=True, alpha=0.5)
        for key, _, color, style in styles:
            fractions = models[key].reshape(-1, group).sum(axis=1)
            ax.stairs(fractions, bins, color=color, linestyle=style, lw=1.7)

    # Use narrower bins and a closer view for slower, less dispersed populations.
    group = 20 if x[-1].std() > 100 else 5
    width = group * (edges[1] - edges[0])
    mid = x[0, 0]
    for i, t in enumerate((5, 30, 60, 100)):
        ax = fig.add_subplot(snapshots[i // 2, i % 2])
        row = np.searchsorted(time, t)
        histogram(ax, x[row], {key: mass[row] for key, mass in predictions.items()}, group)
        radius = min(mid, 4 * x[row].std() + abs(x[row].mean() - mid))
        ax.set(title=f'C{i+1}   {t} s', xlim=(mid - radius, mid + radius))
        if i % 2 == 0:
            ax.set_ylabel(f'Fraction / {width:g} µm')
        if i >= 2:
            ax.set_xlabel('Position (µm)')

    histogram(late, x[time >= 70], equilibria, group)
    late.set(title='D   Simulation at 70–100 s and model equilibria',
             xlabel='Position (µm)', ylabel=f'Fraction / {width:g} µm', xlim=(0, edges[-1]))
    for ax in fig.axes:
        ax.spines[['right', 'top']].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='#e4ebee')
    return fig


def analyze(speed):
    """Fit and plot one speed without replacing the other speed's results."""
    label = run_label(speed)
    results, figures = {}, {}
    with np.load(data_path / f'positions_{label}.npz') as samples:
        length = samples['length'].item()
        edges = np.linspace(0, length, int(length) + 1)  # 1 µm cells
        time = samples['time']
        print(f"Run speed {speed:g} µm/s   |   Start {samples['x0']:g} µm   |   Length {length:g} µm")
        print(f"{'Controller':<13}{'Drift':<13}{'v(mid) µm/s':>12}{'D µm²/s':>12}{'Test W1 µm':>14}")
        for name, control in [('AIF1', 'Logarithmic'), ('AIF2', 'Linear')]:
            train, test = samples[f'{name}_train'], samples[f'{name}_test']
            scores, predictions, equilibria = fit_models(time, edges, train, test, speed)
            for model, score in scores.items():
                print(f"{name:<13}{model:<13}{score['v_mid_um_s']:12.3f}"
                      f"{score['D_um2_s']:12.3f}{score['test_W1_um']:14.3f}")
            title = f'{name}   |   {control} integral control   |   {speed:g} µm/s'
            fig = plot_controller(title, time, edges, test, predictions, equilibria,
                                  samples['s_max'].item())
            helper.save_figure(fig, f'drift_diffusion_{name}_{label}', plot_path)
            results[name] = scores
            figures[name] = fig
        hits = [samples[k] for k in samples.files if k.endswith('_wall_hits')]
        print(f'Agents touching a wall across both seeds and controllers: {np.sum(hits)} / {np.size(hits)}')
    (data_path / f'drift_diffusion_{label}.json').write_text(json.dumps(results, indent=2) + '\n')
    return results, figures


def run(if_cfg=MOTION):
    """Run the paired experiment and display both held-out comparisons."""
    import matplotlib.pyplot as plt

    simulate(if_cfg)
    results, _ = analyze(if_cfg.speed_um_per_s)
    plt.show()
    return results


def load_equilibrium_run(name, *, resimulate=False):
    """Verify that the long recording extends the original test population."""
    label = run_label(MOTION.speed_um_per_s)
    path = data_path / f'positions_{name}_{long_label()}.npz'
    if resimulate or not path.exists():
        simulate_equilibrium(name)
    with np.load(path) as data:
        time, x = data['time'], data['positions']
        hits = int(data['wall_hits'].sum())
    # The extended run must replay the same test seed at shared times.
    with np.load(data_path / f'positions_{label}.npz') as short:
        if not np.array_equal(time, np.arange(0, LONG_CLOCK.t + 1, RECORD_INTERVAL)):
            raise ValueError('Recording times changed. Run with resimulate=True.')
        if not np.array_equal(x[time <= CLOCK.t], short[f'{name}_test'][::RECORD_INTERVAL]):
            raise ValueError(f'{name} does not reproduce the original held-out positions.')
    return time, x, hits


def plot_equilibrium(axes, name, time, edges, pooled, curves):
    """Show distances at each recording and compare pooled positions to equilibrium."""
    distance, histogram = axes
    distance.set(title=f'{name}   |   Distance to each equilibrium',
                 xlabel='Time (s)', xlim=(0, time[-1]))
    distance.axvspan(POOL_START, time[-1], color='#087ba3', alpha=0.12)
    histogram.set(title=f'{name}   |   Positions at {POOL_START}–{LONG_CLOCK.t} s',
                  xlabel='Position (µm)', xlim=(0, FIELD.r_um))
    # Aggregate only for display. All distances use the original 1 µm grid.
    bins = edges[::20]
    histogram.stairs(pooled.reshape(-1, 20).sum(axis=1), bins, fill=True,
                     color='#087ba3', alpha=0.5, label='Simulation')
    for title, color, style, gap, eq in curves:
        distance.plot(time, gap, style, color=color, label=title, lw=1.8)
        histogram.stairs(eq.reshape(-1, 20).sum(axis=1), bins, color=color,
                         linestyle=style, label=title, lw=2)
    distance.legend(frameon=False, loc='upper right', bbox_to_anchor=(0.96, 1))
    histogram.legend(frameon=False, loc='upper left')


def equilibrium_check(*, resimulate=False):
    """Compare the extended test populations to the original 100 s fits."""
    import matplotlib.pyplot as plt

    label = run_label(MOTION.speed_um_per_s)
    fits = json.loads((data_path / f'drift_diffusion_{label}.json').read_text())
    edges = np.linspace(0, FIELD.r_um, int(FIELD.r_um) + 1)
    x0 = FIELD.r_um / 2
    models = [
        ('constant', 'Constant drift', 1.0, '#15293f', '-'),
        ('log', 'Log-gradient drift', x0 / edges[1:-1], '#cf5212', '--'),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout='constrained',
                             sharey='row')
    fig.suptitle(f'Distance to equilibrium at {MOTION.speed_um_per_s:g} µm/s',
                 fontsize=16, weight='bold', color='#192f40')
    results = {}
    distances = {}
    print(f'Pooled positions from {POOL_START} to {LONG_CLOCK.t} s')
    print('Controller   Drift         Observed W1 (µm)   Model W1 (µm)')
    for col, name in enumerate(CONTROLLERS):
        time, x, hits = load_equilibrium_run(name, resimulate=resimulate)
        late = time >= POOL_START
        mass = dd.empirical_masses(x, edges)
        pooled = mass[late].mean(axis=0)
        results[name] = dict(agents_touching_wall=hits, pooled_mean_um=x[late].mean(),
                             pooled_wall_fraction=np.mean((x[late] == 0) | (x[late] == FIELD.r_um)))
        curves = []
        for key, title, profile, color, style in models:
            score = fits[name][key]
            v, D = score['v_mid_um_s'] * profile, score['D_um2_s']
            eq = dd.equilibrium_masses(edges, v, D)
            gap = dd.wasserstein_1d(edges, mass, eq)
            distances[f'{name}_{key}'] = gap
            observed = dd.wasserstein_1d(edges, pooled, eq)
            # At finite time even a perfect model can still be approaching equilibrium.
            prediction = dd.cell_masses(time, edges, v, D, x0=x0)
            residual = dd.wasserstein_1d(edges, prediction[late].mean(axis=0), eq)
            results[name][key] = dict(fit=score, pooled_W1_um=observed,
                                      model_pooled_W1_um=residual,
                                      equilibrium_mean_um=eq @ ((edges[1:] + edges[:-1]) / 2))
            print(f'{name:<13}{key:<14}{observed:>16.1f}{residual:>16.1f}')
            curves.append((title, color, style, gap, eq))
        plot_equilibrium(axes[:, col], name, time, edges, pooled, curves)

    axes[0, 0].set_ylim(bottom=0)
    axes[0, 0].set_ylabel('Wasserstein distance (µm)')
    axes[1, 0].set_ylabel('Fraction per 20 µm bin')
    for ax in axes.flat:
        ax.spines[['right', 'top']].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='#e4ebee')
    stem = f'equilibrium_{long_label()}'
    helper.save_figure(fig, stem, plot_path)
    np.savetxt(data_path / f'{stem}.csv', np.column_stack([time, *distances.values()]),
               delimiter=',', header=','.join(['time_s', *distances]), comments='', fmt='%.6f')
    (data_path / f'{stem}.json').write_text(json.dumps(results, indent=2) + '\n')
    plt.show()
    return results


if __name__ == '__main__':
    run()
