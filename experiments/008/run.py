"""Reproduce the smooth-field and two-peak search experiments in the paper."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from utils import configs, environment, search

DATA = HERE / 'data'
ARTIFACTS = HERE / 'artifacts'
DT = 0.01
SEED = 8000
N_SMOOTH = 16_384
N_PEAK = 2_048
SLOPE = 0.004
PEAKS = configs.SpikeAndSlab(
    r_um=100, s_max=1, base=0.1, local_x=-40, local_radius=34, local_height=0.55,
    global_x=40, global_radius=18,
)


def positions(xs, n):
    """Place n independent trials at each of the specified x coordinates."""
    xy = np.zeros((2, len(xs) * n))
    xy[0] = np.repeat(xs, n)
    return xy


def smooth_trial(field, x0, clock, cfg, *, speed=0, seed=None):
    """Record spatial moments, objective values and cumulative wall contacts."""
    env = environment.build_env(field)
    if isinstance(cfg, configs.AdaptiveIntegrateFire):
        xy = positions([x0], N_SMOOTH)
        sim, rates = search.start_aif(env, cfg, clock, xy, speed=speed, seed=seed)
        rate, lr = rates[0], 0
    else:
        sim = search.start_gradient(env, cfg, clock, positions([x0], 1))
        rate, lr = 0, cfg.lr

    records = []
    touched = np.zeros(sim.N, dtype=bool)
    s, xy = sim.get_data()
    for step in range(round(clock.t / clock.dt) + 1):
        if step:
            s, xy = sim.step()
            touched |= xy[0]**2 + xy[1]**2 >= env.r**2 - 1e-8
        if step % round(0.25 / clock.dt) == 0:
            x = xy[0]
            records.append(dict(
                slope=field.slope, curvature=field.curvature, x0=x0, speed=speed,
                lr=lr, rate_hz=rate, n=sim.N, t=step * clock.dt, mean_x=x.mean(),
                var_x=x.var(), mean_s=s.mean(), se_s=s.std() / np.sqrt(sim.N),
                wall_hits=touched.sum(),
            ))
    if lr:
        # Check the full deterministic trajectory against the discrete recurrence.
        steps = np.rint(np.array([row['t'] for row in records]) / clock.dt)
        if field.curvature:
            expected = x0 * (1 - lr * field.curvature * clock.dt)**steps
        else:
            expected = x0 + steps * lr * clock.dt * field.slope
        np.testing.assert_allclose([row['mean_x'] for row in records], expected, rtol=0, atol=1e-9)
    return pd.DataFrame(records), x


def smooth_fields(dt=DT):
    clock = configs.TimeConfig(t=12, dt=dt)
    runs, densities = [], []
    fields = [(g, 0) for g in (-SLOPE, 0, SLOPE / 2, SLOPE)] + [(0, 4e-5), (0, 8e-5)]
    for i, (g, curvature) in enumerate(fields):
        field = configs.Axial(r_um=100, s_max=1, offset=0.5, slope=g, curvature=curvature)
        x0 = -35 if curvature else 0
        for lr in (500, 1000):
            cfg = configs.GradientDescent(lr=lr, d_step=0)
            run, _ = smooth_trial(field, x0, clock, cfg)
            runs.append(run)
        for speed in (5, 10):
            cfg = configs.AdaptiveIntegrateFire(f_target=4)
            run, x = smooth_trial(field, x0, clock, cfg, speed=speed, seed=SEED + 10 * i + speed)
            runs.append(run)
            if curvature:
                edges = np.arange(-100, 101, 5)
                counts, _ = np.histogram(x, bins=edges)
                densities.append(pd.DataFrame(dict(
                    curvature=curvature, speed=speed, x=edges[:-1] + 2.5,
                    density=counts / (len(x) * 5),
                )))

    # Calibrate only on the flat field and the two opposite steep ramps.
    data = pd.concat(runs, ignore_index=True)
    endpoints = data[data.t == clock.t]
    for speed in (5, 10):
        calibration = endpoints[(endpoints.speed == speed) & (endpoints.curvature == 0)]
        by_slope = calibration.set_index('slope')
        displacement = by_slope.at[SLOPE, 'mean_x'] - by_slope.at[-SLOPE, 'mean_x']
        mobility = displacement / (2 * SLOPE * clock.t)
        diffusion = by_slope.at[0, 'var_x'] / (2 * clock.t)
        data.loc[data.speed == speed, ['mobility', 'diffusion']] = [mobility, diffusion]
    data.loc[data.lr > 0, 'mobility'] = data.lr
    data.loc[data.lr > 0, 'diffusion'] = 0
    for _, rows in data.groupby(['slope', 'curvature', 'speed', 'lr']):
        first = rows.iloc[0]
        field = configs.Axial(r_um=100, s_max=1, offset=0.5, slope=first.slope, curvature=first.curvature)
        mean, variance = search.axial_moments(
            field, rows.t, first.x0, first.mobility, first.diffusion,
        )
        data.loc[rows.index, 'predicted_x'] = mean
        data.loc[rows.index, 'predicted_var'] = variance
    return data, pd.concat(densities, ignore_index=True)


def peak_outcomes(sim, clock):
    """Follow every step. Cap each time to first exit at the observation horizon."""
    local_exit = np.full(sim.N, clock.t, dtype=float)
    global_exit = np.full(sim.N, clock.t, dtype=float)
    core_steps = np.zeros(sim.N, dtype=int)
    steps = round(clock.t / clock.dt)
    for step in range(1, steps + 1):
        _, (x, y) = sim.step()
        local_sq = (x - PEAKS.local_x)**2 + y**2
        global_sq = (x - PEAKS.global_x)**2 + y**2
        t = step * clock.dt
        local_exit[(local_sq >= PEAKS.local_radius**2) & (local_exit > t)] = t
        global_exit[(global_sq >= PEAKS.global_radius**2) & (global_exit > t)] = t
        core_steps += global_sq < (PEAKS.global_radius / 2)**2
    return dict(
        left_local_10s=local_exit <= 10,
        reached_core=core_steps > 0,
        core_fraction=core_steps / steps,
        global_residence_s=global_exit,
        final_s=sim.get_s(),
    )


def peak_search(dt=DT):
    clock = configs.TimeConfig(t=60, dt=dt)
    env = environment.build_env(PEAKS)
    starts = [PEAKS.local_x, 0, PEAKS.global_x]
    records = []
    for i, target in enumerate((0.5, 1, 2, 4, 8, None)):
        if target is None:
            # Blind control has the same constant drive as the f=4 flat-field run.
            cfg = configs.AdaptiveIntegrateFire(f_target=4, k=0)
        else:
            cfg = configs.AdaptiveIntegrateFire(f_target=target)
        xy = positions(starts, N_PEAK)
        sim, rates = search.start_aif(env, cfg, clock, xy, speed=10, seed=SEED + 100 + i)
        outcomes = peak_outcomes(sim, clock)
        for j, x0 in enumerate(starts):
            record = dict(x0=x0, f_target=cfg.f_target, k=cfg.k, n=N_PEAK, rate_hz=rates[j * N_PEAK])
            for key, values in outcomes.items():
                if key == 'left_local_10s' and x0 != PEAKS.local_x:
                    continue
                if key == 'global_residence_s' and x0 != PEAKS.global_x:
                    continue
                sample = values.reshape(len(starts), N_PEAK)[j]
                record[key] = sample.mean()
                record[key + '_se'] = sample.std(ddof=1) / np.sqrt(N_PEAK)
            records.append(record)

    # Include off-centre starts to test convergence within each peak.
    gradient = []
    for lr in (500, 1000):
        cfg = configs.GradientDescent(lr=lr, d_step=0)
        xy = positions(starts + [-25, 48], 1)
        sim = search.start_gradient(env, cfg, clock, xy)
        outcomes = peak_outcomes(sim, clock)
        gradient.append(pd.DataFrame(dict(
            lr=lr, x0=xy[0], final_x=sim.agent_xy[0], final_s=outcomes['final_s'],
            reached_core=outcomes['reached_core'],
        )))
    return pd.DataFrame(records), pd.concat(gradient, ignore_index=True)


def main():
    if __package__:
        from .figures import plot_results
    else:
        from figures import plot_results

    DATA.mkdir(exist_ok=True)
    ARTIFACTS.mkdir(exist_ok=True)
    print('Simulating linear and quadratic fields...', flush=True)
    smooth, density = smooth_fields()
    print('Simulating the spike-and-slab field...', flush=True)
    peaks, gradient = peak_search()
    for name, frame in [('smooth', smooth), ('density', density), ('peaks', peaks), ('gradient', gradient)]:
        frame.to_csv(DATA / f'{name}.csv', index=False)
    plot_results(ARTIFACTS, smooth, density, peaks, PEAKS)
    print(f'Saved tables in {DATA} and figures in {ARTIFACTS}.')


if __name__ == '__main__':
    main()
