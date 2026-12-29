"""AIF step and ramp responses and closed-loop Bacteria + LIF trials."""

from copy import copy

import numpy as np

from . import configs, environment, interface, motor, optimizer


def adaptation_step(cfg, baseline, delta, *, duration, dt=0.001):
    """Record K and motor input i after a sustained concentration step.

    Each column is one adapted baseline. Row zero is the pre-step state.
    Later rows pair K after each update with the activity used to update
    both K and motor voltage during that step.
    """
    start = np.atleast_1d(np.asarray(baseline, dtype=float))
    if start.ndim != 1 or not start.size or not np.all(np.isfinite(start) & (start > 0)):
        raise ValueError("Expected positive finite baselines in a scalar or 1D array.")
    target = start + delta
    if target.shape != start.shape or not np.all(np.isfinite(target) & (target >= 0)):
        raise ValueError("Expected one nonnegative finite target per baseline.")
    if not 0 < dt <= duration or not np.isfinite(duration):
        raise ValueError("Require 0 < dt <= duration and a finite duration.")
    steps = round(duration / dt)
    if not np.isclose(steps * dt, duration, rtol=0, atol=1e-10):
        raise ValueError("Duration must be a multiple of dt.")

    trial = copy(cfg)
    trial.N = start.size
    agent = optimizer.assemble_optimizer(trial, configs.TimeConfig(t=duration, dt=dt, unit="s"))
    agent._initialize(start)
    k = np.empty((steps + 1, trial.N))
    activity = np.empty_like(k)
    k[0], activity[0] = agent.get_k(), agent.get_i()
    for j in range(1, steps + 1):
        agent.step(target)
        k[j], activity[j] = agent.get_k(), agent.get_i()
    return np.arange(steps + 1) * dt, k, activity


def step_run_response(cfg, deltas, *, baseline=1., onset=1., duration=20., dt=0.001):
    """Record CW during a stimulus step and time the first full CCW interval.

    Row j is the motor decision for [j*dt, (j+1)*dt). Runs already in
    progress at onset are skipped. Unfinished runs have NaN duration.
    """
    changes = np.atleast_1d(np.asarray(deltas, dtype=float))
    if changes.ndim != 1 or not np.isfinite(changes).all() or np.any(baseline + changes < 0):
        raise ValueError("Provide finite steps that keep the input nonnegative.")
    if not (dt > 0 and 0 < onset < duration):
        raise ValueError("Require dt > 0 and 0 < onset < duration.")
    switch, count = round(onset / dt), round(duration / dt)
    if not np.allclose([switch * dt, count * dt], [onset, duration], rtol=0, atol=1e-10):
        raise ValueError("Onset and duration must be multiples of dt.")

    trial = copy(cfg)
    trial.N = changes.size
    agent = optimizer.assemble_optimizer(trial, configs.TimeConfig(t=duration, dt=dt, unit="s"))
    before = np.full(changes.size, baseline, dtype=float)
    after = before + changes
    agent._initialize(before)
    cw = np.empty((count, changes.size), dtype=bool)
    for j in range(count):
        agent.step(before if j < switch else after)
        cw[j] = agent.get_cw()

    starts = np.full(changes.size, np.nan)
    runs = np.full(changes.size, np.nan)
    for col, states in enumerate(cw.T):
        releases = np.flatnonzero(states[switch - 1:-1] & ~states[switch:]) + switch
        if releases.size:
            start = releases[0]
            starts[col] = start * dt
            onsets = np.flatnonzero(states[start:])
            if onsets.size:
                runs[col] = onsets[0] * dt
    return np.arange(count) * dt, cw, starts, runs


def first_run_durations(cfg, baseline, rate, *, dt=0.001, horizon=2.0):
    """Seconds until the next tumble under S(t) = baseline + rate * t.

    Broadcast the inputs to run one deterministic AIF trial per pair. Start
    the clock at release from the initial tumble. NaN means no new tumble
    by the horizon. All ramps must stay positive throughout the window.
    """
    baseline, rate = np.broadcast_arrays(np.asarray(baseline, float), np.asarray(rate, float))
    if not 0 < dt <= horizon or not np.isfinite(horizon):
        raise ValueError("Require 0 < dt <= horizon < infinity.")
    steps = round(horizon / dt)
    if not np.isclose(steps * dt, horizon):
        raise ValueError("The horizon must be a multiple of dt.")
    start, slope = baseline.ravel(), rate.ravel()
    endpoints = np.array([start, start + slope * horizon])
    if not np.all(np.isfinite(endpoints) & (endpoints > 0)):
        raise ValueError("Ramps must stay finite and positive.")

    clock = configs.TimeConfig(t=horizon, dt=dt, unit="s")
    trial_cfg = copy(cfg)
    trial_cfg.N = start.size
    agent = optimizer.assemble_optimizer(trial_cfg, clock)
    agent._initialize(start)
    # At the adapted input all trials have the same motor phase.
    agent.step(start)
    if not agent.get_cw().all():
        raise ValueError("Expected an initial tumble at the adapted input.")
    for _ in range(steps):
        agent.step(start)
        if not agent.get_cw().any():
            break
    else:
        raise ValueError("Initial tumble lasted beyond the horizon.")

    duration = np.full(start.shape, np.nan)
    for step in range(1, steps + 1):
        t = step * dt
        agent.step(start + slope * t)
        onset = agent.get_cw() & np.isnan(duration)
        duration[onset] = t
        if np.isfinite(duration).all():
            break
    return duration.reshape(baseline.shape)


class ExponentialRamp(environment.Circle):
    """S(x, y) = base * exp(g * x), with constant log gradient (g, 0)."""

    def __init__(self, base, g, radius):
        if not np.isfinite(base) or base < 0:
            raise ValueError("The ramp baseline must be finite and nonnegative.")
        super().__init__(configs.EnvironmentConfig(
            r_um=radius, s_max=base * np.exp(abs(g) * radius),
        ))
        self.base = base
        self.g = g
        self.s_min = base * np.exp(-abs(g) * radius)

    def _get_s(self, xy):
        return self.base * np.exp(self.g * xy[0])

    def get_grad(self, xy):
        s = self._get_s(xy)
        return np.array([self.g * s, np.zeros_like(s)])


def lif_cycle(lif, clock, activity):
    """Sample both voltages over one complete cycle at the adapted input."""
    drive = np.array([activity])
    unit = motor.LeakyIntegrateFireMotor(lif, clock, drive, N=1)
    states = []
    for step in range(round(15 / clock.dt)):
        # step() tests the old voltage before reset and integration.
        if step * clock.dt >= 5 and unit.get_v()[0] >= lif.v_threshold:
            if states:
                return np.stack(states, axis=1)
            states.append(unit.state[:, 0].copy())
        elif states:
            states.append(unit.state[:, 0].copy())
        unit.step(drive)
    raise ValueError("No complete adapted LIF cycle between 5 and 15 seconds.")


def start_bacteria(env, controller, lif, clock, xy, *, speed, seed):
    """Adapt K to each starting position and randomize heading and LIF phase."""
    if clock.unit != 's':
        raise ValueError("Use seconds for the chemotaxis clock.")
    pop = configs.PopulationConfig(n=xy.shape[1])
    motion = configs.InterfaceConfig(
        random_c0=False, speed_um_per_s=speed, angle_rad_per_s=0, random_hd_sign=False,
    )
    sim = interface.EnvBacInterface2D(env, controller, motion, lif, clock, pop)
    sim.agent_xy[:] = xy
    sim.agent._initialize(sim.sense())
    sim.rng = np.random.default_rng(seed)
    sim.agent_hd[:] = sim.rng.uniform(-np.pi, np.pi, pop.n)
    cycle = lif_cycle(lif, clock, controller.i_st)
    phases = sim.rng.integers(cycle.shape[1], size=pop.n)
    sim.agent.motors.state[:] = cycle[:, phases]
    sim.tumble_memory[:] = sim.agent.get_cw()
    return sim


def advance_lif_bin(sim, steps):
    """Advance one time bin and return per-agent spikes, CW onsets and CW steps."""
    spikes = np.zeros(sim.N, dtype=int)
    onsets = np.zeros(sim.N, dtype=int)
    cw_steps = np.zeros(sim.N, dtype=int)
    lif = sim.agent.motors
    for _ in range(steps):
        spikes += lif.get_v() >= lif.config.v_threshold
        previous = sim.tumble_memory.copy()
        sim.advance()
        cw_steps += sim.tumble_memory
        onsets += sim.tumble_memory & ~previous
    return spikes, onsets, cw_steps
