# 2026/12/15
# Video on chemotaxis, sig env -- why is it spiking synchronously?
# Because initialize at steady state, no noise. Most are not affected by gradient, thus fire at the same time.
import argparse
import json
from pathlib import Path

import numpy as np

if not __package__:
    import sys

    project_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(project_root))

from utils import configs, environment, experiments, interface, video
from utils import drift_diffusion as dd

plot_path = Path(__file__).resolve().parent / 'artifacts/'
data_path = Path(__file__).resolve().parent / 'data/'

P_CFG = configs.PopulationConfig(n=100)
B_CFG = configs.BacteriaConfig(N=1000, c=1, n=6, i_st=0.5)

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


class AbsoluteInput1D(interface.Interface1D):
    """Control with log(input) = sensed S - 1, matching value and gain at S=1."""

    def sense(self):
        # Apply after identical sensor noise and clipping, including at initialization.
        return np.exp(super().sense() - 1)


def noisy_population(env, seed, *, x0=0, n=1000, duration=150, noise_sd=0.05,
                     sensor=interface.Interface1D):
    """Use the notebook's 1D FN controller and record true positions each second."""
    clock = configs.TimeConfig(t=duration, dt=0.001, unit='s')
    motion = configs.InterfaceConfig(
        random_c0=False, speed_um_per_s=10, angle_rad_per_s=0, random_hd_sign=False,
        noise=True, noise_sd=noise_sd,
    )
    sim = sensor(
        env, configs.BacteriaConfig(c=1, n=6, i_st=0.2), FN_MOTOR_CONFIG,
        motion, clock, configs.PopulationConfig(n=n), seed=seed, x0=x0,
    )
    return dd.record_positions(sim, duration)


def simulate_absolute_control():
    """Pair with the 400 µm slope using the same seeds and initial conditions."""
    env = environment.Slope(r_um=400, s_max=4)
    time, train = noisy_population(env, 0, x0=100, duration=90, sensor=AbsoluteInput1D)
    _, test = noisy_population(env, 1, x0=100, duration=90, sensor=AbsoluteInput1D)
    data_path.mkdir(exist_ok=True)
    np.savez_compressed(data_path / 'absolute_400um.npz', time=time, train=train, test=test)


def simulate_transport(length=400):
    """Generate independent calibration and validation populations for both fields."""
    samples = {}
    x0, s_max, level = (100, 4, 1) if length == 400 else (0, 1, 0.5)
    duration = 90 if length == 400 else 150
    slope = environment.Slope(r_um=length, s_max=s_max)
    flat = environment.Slab(r_um=length, level=level)
    flat.s_max = s_max  # Match the noisy sensor's upper limit on both fields.
    for name, env, seed in [('slope', slope, 0), ('flat', flat, 2)]:
        print(f'Simulating {name} populations...', flush=True)
        time, samples[name + '_train'] = noisy_population(env, seed, x0=x0, duration=duration)
        _, samples[name + '_test'] = noisy_population(env, seed + 1, x0=x0, duration=duration)
    data_path.mkdir(exist_ok=True)
    np.savez_compressed(data_path / f'positions_{length}um.npz', time=time, length=length,
                        x0=x0, s_max=s_max, flat_level=level, **samples)
    if length == 400:
        simulate_absolute_control()


def compare_sensing(time, edges, train, test):
    """Fit the slope and two controls on independent training and validation seeds."""
    x0 = train['slope'][0, 0]
    # S = x/100, so ∂x log S = 1/x. Normalize to a unit profile at the start.
    models = {'constant': 1.0, 'log': x0 / edges[1:-1], 'zero': 0.0}
    results, predictions = {}, {}
    for name in train:
        observed = dd.empirical_masses(train[name], edges)
        validation = dd.empirical_masses(test[name], edges)
        for window, end in [('full', len(time)), ('interior', 30)]:
            if name == 'flat' and window == 'interior':
                continue
            for model, profile in models.items():
                if model == 'log' and name != 'slope':
                    continue
                if model == 'zero' and (window == 'interior' or name == 'absolute'):
                    continue
                key = f'{name}_{window}_{model}'
                initial = 0.01 if name == 'flat' else (20 if model == 'log' else 10)
                v, D = dd.fit_transport(time[:end], edges, observed[:end], x0=x0,
                                        profile=profile, zero_drift=model == 'zero', initial_v=initial)
                mass = dd.cell_masses(time[:end], edges, v * profile, D, x0=x0)
                error = dd.transport_error(edges, mass, validation[:end])
                results[key] = dict(v_at_start_um_s=v, D_um2_s=D, test_mean_W1_um=error)
                predictions[key] = mass

        x = test[name]
        moving = np.diff(x[1:30], axis=0)
        results[name] = dict(
            speed_1_to_29_um_s=moving.mean(),
            max_deviation_from_full_speed_um_s=np.max(np.abs(moving - 10)),
            variance_1s_um2=x[1].var(), variance_29s_um2=x[29].var(),
            test_wall_fraction_90s=np.mean(x[-1] == edges[-1]),
            test_ever_at_wall=np.mean((x == edges[-1]).any(axis=0)),
        )
    return results, predictions


def analyze_interior_start():
    with np.load(data_path / 'positions_400um.npz') as samples, np.load(
            data_path / 'absolute_400um.npz') as control:
        time = samples['time']
        edges = np.linspace(0, 400, 1601)
        train = dict(slope=samples['slope_train'], flat=samples['flat_train'], absolute=control['train'])
        test = dict(slope=samples['slope_test'], flat=samples['flat_test'], absolute=control['test'])
    results, predictions = compare_sensing(time, edges, train, test)
    (data_path / 'drift_diffusion_400um.json').write_text(json.dumps(results, indent=2) + '\n')
    fig = plot_sensing(time, edges, test, predictions, results)
    plot_path.mkdir(exist_ok=True)
    fig.savefig(plot_path / 'drift_diffusion_400um.png', dpi=180)
    return results, fig


def analyze_transport(length=400):
    """Fit each field on one seed and evaluate it on the other without refitting."""
    if length == 400:
        return analyze_interior_start()
    with np.load(data_path / f'positions_{length}um.npz') as samples:
        time = samples['time']
        edges = np.linspace(0, length, 4 * length + 1)
        results, predictions, positions = {}, {}, {}
        for name in ('slope', 'flat'):
            train = dd.empirical_masses(samples[name + '_train'], edges)
            positions[name] = samples[name + '_test']
            test = dd.empirical_masses(positions[name], edges)
            for zero in (False, True):
                key = name + '_zero_drift' if zero else name
                v, D = dd.fit_transport(time, edges, train, zero_drift=zero)
                mass = dd.cell_masses(time, edges, v, D)
                results[key] = dict(v_um_s=v, D_um2_s=D, Pe=v * edges[-1] / D,
                                    test_mean_W1_um=dd.transport_error(edges, mass, test))
                if not zero:
                    predictions[name] = mass

    x = positions['slope']
    centers = (edges[1:] + edges[:-1]) / 2
    mass = predictions['slope']
    results['slope'].update(
        test_wall_fraction_150s=np.mean(x[-1] == length),
        test_wall_fraction_120_to_150s=np.mean(x[time >= 120] == length),
        test_ever_at_wall=np.mean((x == length).any(axis=0)),
        test_peak_variance_um2=x.var(axis=1).max(),
        model_peak_variance_um2=(mass @ centers**2 - (mass @ centers)**2).max(),
    )
    (data_path / f'drift_diffusion_{length}um.json').write_text(json.dumps(results, indent=2) + '\n')
    fig = plot_transport(time, edges, positions, predictions, results)
    plot_path.mkdir(exist_ok=True)
    fig.savefig(plot_path / f'drift_diffusion_{length}um.png', dpi=180)
    return results, fig


def plot_sensing(time, edges, test, predictions, results):
    """Display the two full-window fits against the same held-out slope population."""
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(12, 8.5), layout='constrained')
    grid = fig.add_gridspec(2, 2)
    mean = fig.add_subplot(grid[0, 0])
    variance = fig.add_subplot(grid[0, 1])
    snapshots = grid[1, 0].subgridspec(2, 2)
    late = fig.add_subplot(grid[1, 1])
    fig.suptitle('1D chemotaxis    |    L = 400 µm     ·     x₀ = 100 µm     ·     S(x) = x / 100',
                 fontsize=15, weight='bold', color='#192f40')

    blue = '#097399'
    styles = [('constant', 'Constant drift', '#192f40', '-'),
              ('log', 'Log-gradient drift', '#c34e15', '--')]
    x = test['slope']
    centers = (edges[1:] + edges[:-1]) / 2
    mean.scatter(time, x.mean(axis=1) / 100, s=14, color=blue, label='Simulation')
    mean.plot(time, np.ones_like(time), ':', color='#65767e', label='Flat S = 1')
    variance.scatter(time[1:], x[1:].var(axis=1), color=blue, s=14)
    for model, label, color, style in styles:
        mass = predictions['slope_full_' + model]
        mu = mass @ centers
        var = mass @ centers**2 - mu**2
        mean.plot(time, mu / 100, style, color=color, label=label)
        variance.plot(time[1:], var[1:], style, color=color)
    mean.set(title='A   Mean concentration', ylabel='Mean S', xlabel='Time (s)', ylim=(0.8, 4.2))
    mean.legend(loc='center right', frameon=False)
    variance.set(title='B   Population spread', ylabel='Position variance (µm²)',
                 yscale='log', xlabel='Time (s)')
    for panel in [mean, variance]:
        panel.set_xticks(np.arange(0, time[-1] + 1, 10))
        panel.set_xlim(-1, time[-1] + 1)

    for i, t in enumerate([5, 30, 60, 90]):
        panel = fig.add_subplot(snapshots[i // 2, i % 2])
        row = np.searchsorted(time, t)
        group = 20 if t <= 30 else 4
        bins = edges[::group]
        panel.stairs(np.histogram(x[row], bins)[0] / x.shape[1], bins,
                     color=blue, fill=True, alpha=0.5)
        for model, _, color, style in styles:
            mass = predictions['slope_full_' + model][row].reshape(-1, group).sum(axis=1)
            panel.stairs(mass, bins, color=color, linestyle=style)
        limits = [(60, 300), (280, 400), (380, 400), (380, 400)]
        panel.set(xlim=limits[i], title=f'C{i+1}   {t} s  ·  {bins[1]:g} µm bins')
        if i % 2 == 0:
            panel.set_ylabel('Bin fraction')
        if i >= 2:
            panel.set_xlabel('Position (µm)')

    bins = edges[::4]
    tail = x[time >= 60]
    late.stairs(np.histogram(tail, bins)[0] / tail.size, bins, color=blue, fill=True,
                alpha=0.5, label='Simulation, 60–90 s')
    for model, label, color, style in styles:
        fit = results['slope_full_' + model]
        v, D = fit['v_at_start_um_s'], fit['D_um2_s']
        if model == 'constant':
            steady = dd.equilibrium_masses(bins, v, D)
        else:
            # With v(x) = 100 v / x, zero flux gives p(x) proportional to x^(100 v/D).
            steady = np.diff((bins / bins[-1])**(1 + 100 * v / D))
        late.stairs(steady, bins, color=color, linestyle=style, lw=2, label=label)
    late.set(title='D   Late distribution and predicted equilibria', xlabel='Position (µm)',
             ylabel='Fraction per 1 µm bin', xlim=(380, 400))
    late.legend(loc='upper left', frameon=False)
    for panel in fig.axes:
        panel.spines[['right', 'top']].set_visible(False)
        panel.set_axisbelow(True)
        panel.grid(axis='y', color='#e4ebee')
    return fig


def plot_transport(time, edges, positions, predictions, results):
    """Compare held-out trajectories with transient and equilibrium predictions."""
    import matplotlib.pyplot as plt

    blue, orange, ink = '#086993', '#b65017', '#192f40'
    fig = plt.figure(figsize=(12, 8), layout='constrained')
    grid = fig.add_gridspec(2, 2)
    mean = fig.add_subplot(grid[0, 0])
    variance = fig.add_subplot(grid[0, 1])
    snapshots = grid[1, 0].subgridspec(2, 2)
    late = fig.add_subplot(grid[1, 1])
    fit = results['slope']
    fig.suptitle(f"L = {edges[-1]:g} µm     |     Slope fit     v = {fit['v_um_s']:.2f} µm/s"
                 f"     D = {fit['D_um2_s']:.2f} µm²/s     Pe = {fit['Pe']:.1f}",
                 fontsize=15, color=ink, weight='bold')

    centers = (edges[1:] + edges[:-1]) / 2
    for name, color in [('slope', blue), ('flat', orange)]:
        x = positions[name]
        mass = predictions[name]
        mu = mass @ centers
        var = mass @ centers**2 - mu**2
        mu[0] = 0  # The exact initial position is the wall.
        mean.scatter(time, x.mean(axis=1) / edges[-1], s=10, color=color, label=name.capitalize())
        mean.plot(time, mu / edges[-1], '--', color=color)
        variance.scatter(time, x.var(axis=1), s=10, color=color)
        variance.plot(time, var, '--', color=color)

    mean.set(title='A   Mean position (equals mean S on the slope)', ylabel='Mean x / L',
             xlabel='Time (s)', ylim=(-0.03, 1.05))
    mean.plot([], [], '--', color=ink, label='Model')
    mean.legend(loc='center right', frameon=False)
    variance.set(title='B   Population spread', ylabel='Position variance (µm²)', xlabel='Time (s)')
    for panel in [mean, variance]:
        panel.set_xticks(np.arange(0, 151, 15))
        panel.set_xlim(-1, 151)

    # Aggregate fine model cells into matched observation bins.
    x = positions['slope']
    for i, t in enumerate([5, 30, 60, 150]):
        panel = fig.add_subplot(snapshots[i // 2, i % 2])
        row = np.searchsorted(time, t)
        # Show the entire slope until the population is close to the right wall.
        near_wall = np.quantile(x[row], 0.01) >= edges[-1] - 10
        group = 4 if near_wall else 20
        bins = edges[::group]
        model = predictions['slope'][row].reshape(-1, group).sum(axis=1)
        panel.stairs(np.histogram(x[row], bins)[0] / x.shape[1], bins,
                     color=blue, fill=True, alpha=0.45)
        panel.stairs(model, bins, color=ink, lw=1.6)
        panel.set(xlim=(edges[-1] - 10 if near_wall else 0, edges[-1]),
                  title=f'C{i+1}   {t} s  ·  {bins[1]:g} µm bins')
        if i % 2 == 0:
            panel.set_ylabel('Bin fraction')
        if i >= 2:
            panel.set_xlabel('Position (µm)')

    bins = edges[::4]
    tail = x[time >= 120]
    steady = dd.equilibrium_masses(bins, fit['v_um_s'], fit['D_um2_s'])
    late.stairs(np.histogram(tail, bins)[0] / tail.size, bins, color=blue, fill=True,
                alpha=0.45, label='Simulation, 120–150 s')
    late.stairs(steady, bins, color=ink, lw=2, label='Model equilibrium')
    late.set(title='D   Late slope distribution near the wall', xlabel='Position (µm)',
             ylabel='Fraction per 1 µm bin', xlim=(edges[-1]-10, edges[-1]))
    late.legend(loc='upper left', frameon=False)
    for panel in fig.axes:
        panel.spines[['right', 'top']].set_visible(False)
        panel.set_axisbelow(True)
        panel.grid(axis='y', color='#e4ebee')
    return fig


def chemotaxis_video():
    p_cfg = configs.PopulationConfig(n=100)
    b_cfg = configs.BacteriaConfig(c=1, n=6, i_st=0.5)
    m_cfg = FN_MOTOR_CONFIG
    e_cfg = SIG_ENV_CONFIG
    t_cfg = configs.TimeConfig(t=50, dt=0.001, unit='s')

    if_cfg = configs.InterfaceConfig(random_c0=True, speed_um_per_s=5, angle_rad_per_s=20, random_hd_sign=True)
    r_cfg = configs.RecordConfig(metric=None, dt=0.001)

    time, env, data = experiments.run_chemotaxis2D(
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
    parser = argparse.ArgumentParser()
    parser.add_argument('--drift-diffusion', action='store_true', help='Run the noisy 1D fit')
    parser.add_argument('--length', type=int, choices=[100, 200, 400], default=400, help='1D length in µm')
    args = parser.parse_args()
    if args.drift_diffusion:
        simulate_transport(args.length)
        print(json.dumps(analyze_transport(args.length)[0], indent=2))
    else:
        print(chemotaxis_video())
