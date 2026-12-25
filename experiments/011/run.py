"""Benchmark population drift and motor output. See design.md for the protocol."""

from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from utils import chemotaxis, configs, environment, optimizer

CONTROLLER = configs.BacteriaConfig(c=1, n=6, i_st=0.5)
LIF = configs.LeakyIntegrateFire(k1=1.85, k2=25, v_eqm=0.33)
CLOCK = configs.TimeConfig(t=20, dt=0.005)
N = 16_384
SPEED = 20
RADIUS = 600
BIN = 0.05
G = 0.004


def conditions():
    """Yield condition name, test, field and initial x in µm."""
    ramps = [
        ('minus', 'fit', 1, -G), ('plus', 'fit', 1, G),
        ('flat', 'ramp', 1, 0),
        ('weak-', 'ramp', 1, -G / 2), ('weak+', 'ramp', 1, G / 2),
        ('steep-', 'ramp', 1, -2 * G), ('steep+', 'ramp', 1, 2 * G),
        ('dim', 'scale', 0.25, G), ('bright', 'scale', 4, G),
        ('low', 'slope', 0.5, 2 * G), ('high', 'slope', 2, G / 2),
    ]
    for name, test, base, g in ramps:
        yield name, test, chemotaxis.ExponentialRamp(base, g, RADIUS), 0
    peak = environment.Gaussian(configs.Gaussian(r_um=RADIUS, width=150 / RADIUS, s_max=1))
    yield 'left', 'peak', peak, -180
    yield 'right', 'peak', peak, 180


def population(env, x0, seed, *, n=N, clock=CLOCK):
    xy = np.zeros((2, n))
    xy[0] = x0
    sim = chemotaxis.start_bacteria(env, CONTROLLER, LIF, clock, xy, speed=SPEED, seed=seed)
    counts = np.zeros((4, n), dtype=int)
    steps = round(BIN / clock.dt)
    bins = round(clock.t / BIN)
    if not np.isclose(steps * clock.dt, BIN) or not np.isclose(bins * BIN, clock.t):
        raise ValueError("Use whole integration steps per bin and whole bins per trial.")
    if abs(x0) + SPEED * clock.t >= env.r:
        raise ValueError("Increase the radius to exclude wall contacts.")

    records = []
    for b in range(bins + 1):
        if b:
            spikes, onsets, cw = chemotaxis.advance_lif_bin(sim, steps)
            counts += np.stack([spikes, onsets, cw, spikes > 0])
        if b % 10 == 0 or b == bins:
            s, (x, y) = sim.get_data()
            records.append(dict(
                t=b * BIN, dx=x.mean() - x0, dy=y.mean(), sd_x=x.std(ddof=1),
                se_x=x.std(ddof=1) / np.sqrt(n), se_y=y.std(ddof=1) / np.sqrt(n),
                mean_s=s.mean(), se_s=s.std(ddof=1) / np.sqrt(n),
            ))

    events = dict(n=n, seed=seed)
    for key, values, divisor in zip(
        ['spikes_hz', 'onsets_hz', 'cw_fraction', 'occupied'],
        counts, [clock.t, clock.t, bins * steps, bins],
    ):
        events[key] = values.mean() / divisor
        events[key + '_se'] = values.std(ddof=1) / (np.sqrt(n) * divisor)
    return pd.DataFrame(records), events


def gradient_path(env, x0, lr, times, *, log, clock=CLOCK):
    """Pass the negative loss gradient to GradientDescent.step, which adds it."""
    cfg = configs.GradientDescent(lr=lr, d_step=0)
    gd = optimizer.GradientDescent(configs.PopulationConfig(n=1), cfg, clock)
    xy = np.array([[float(x0)], [0.]])
    step = 0
    path = []
    for t in times:
        while step < round(t / clock.dt):
            direction = env.get_grad(xy)
            if log:
                direction /= env.get_s(xy)
            xy += gd.step(direction)
            if np.linalg.norm(xy) >= env.r:
                raise ValueError("GD reached the wall. The unbounded comparison is invalid.")
            step += 1
        path.append((xy[0, 0] - x0, env.get_s(xy)[0]))
    return np.array(path).T


def run():
    trials = list(conditions())
    traces, events = {}, {}
    for seed, (name, test, env, x0) in enumerate(trials, start=11000):
        print(f'{name} ({test})', flush=True)
        trace, counts = population(env, x0, seed)
        start = np.array([[float(x0)], [0.]])
        trace['name'], trace['test'], trace['x0'] = name, test, x0
        trace['s0'] = env.get_s(start)[0]
        trace['g0'] = env.get_grad(start)[0, 0] / trace.s0.iloc[0]
        traces[name], events[name] = trace, counts

    plus, minus = traces['plus'].iloc[-1], traces['minus'].iloc[-1]
    lr = (plus.dx - minus.dx) / (2 * G * CLOCK.t)
    lr_se = np.hypot(plus.se_x, minus.se_x) / (2 * G * CLOCK.t)
    if lr <= 0:
        raise ValueError("Calibration failed to produce uphill drift.")
    for name, _, env, x0 in trials:
        frame = traces[name]
        for key in ('raw', 'log'):
            frame[key + '_dx'], frame[key + '_s'] = gradient_path(
                env, x0, lr, frame.t, log=(key == 'log'),
            )
    paths = pd.concat(traces.values(), ignore_index=True)
    paths['lr'], paths['lr_se'] = lr, lr_se
    endpoints = paths[paths.t == CLOCK.t].set_index('name')
    return paths, endpoints.join(pd.DataFrame.from_dict(events, orient='index'))


def scores(endpoints):
    """Held-out displacement errors, with a zero-drift reference."""
    rows = []
    for group, tests in [('ramps', ['ramp']), ('peaks', ['peak']), ('sensitivity', ['scale', 'slope'])]:
        rows_in_test = endpoints[endpoints.test.isin(tests)]
        observed = rows_in_test.dx
        rms = np.sqrt(np.mean(observed ** 2))
        for key in ('raw', 'log'):
            rmse = np.sqrt(np.mean((observed - rows_in_test[key + '_dx']) ** 2))
            rows.append(dict(group=group, gd=key, rmse=rmse, observed_rms=rms, relative=rmse / rms))
    return pd.DataFrame(rows)


def refinement():
    """Repeat a flat field, a steep ramp and a Gaussian start at half dt."""
    clock = replace(CLOCK, dt=CLOCK.dt / 2)
    rows = []
    for seed, (name, _, env, x0) in enumerate(conditions(), start=12000):
        if name in ('flat', 'steep+', 'left'):
            path, events = population(env, x0, seed, n=N // 4, clock=clock)
            rows.append(dict(name=name, dt=clock.dt, **path.iloc[-1].to_dict(), **events))
    return pd.DataFrame(rows)


def main():
    data = HERE / 'data'
    data.mkdir(exist_ok=True)
    paths, endpoints = run()
    errors = scores(endpoints)
    paths.to_csv(data / 'paths.csv', index=False)
    endpoints.to_csv(data / 'endpoints.csv')
    errors.to_csv(data / 'errors.csv', index=False)
    refinement().to_csv(data / 'refinement.csv', index=False)
    print(errors.to_string(index=False))
    if __package__:
        from .figures import plot_results
    else:
        from figures import plot_results
    plot_results(paths, endpoints, HERE / 'artifacts')


if __name__ == '__main__':
    main()
