"""Initial conditions and moment predictions for spatial search experiments."""

import numpy as np

from . import configs, interface, optimizer


def constant_response(cfg, levels, dt, *, settle_s=150, sample_s=100):
    """Return post-settling (V, w) samples and spikes/s at each constant S.

    The sample array has shape (time, state, level). Each column provides a
    pool of initial phases for searches starting at that stimulus level.
    """
    levels = np.atleast_1d(levels)
    pop = configs.PopulationConfig(n=len(levels))
    unit = optimizer.AdaptiveIntegrateFire(pop, cfg, configs.TimeConfig(dt=dt))
    drive = 1 - 2 * levels
    for _ in range(round(settle_s / dt)):
        unit.step(drive)

    steps = round(sample_s / dt)
    states = np.empty((steps, 2, pop.n))
    counts = np.zeros(pop.n, dtype=int)
    for i in range(steps):
        unit.step(drive)
        states[i] = unit.state
        counts += unit.spiked
    return states, counts / (steps * dt)


def start_aif(env, cfg, clock, xy, *, speed, seed):
    """Start trials at specified (2, n) positions with random headings and phases.

    Intended for batches with few distinct starting concentrations. Return
    the simulation and the measured constant-input rate for each trial.
    """
    if clock.unit != 's':
        raise ValueError('Use seconds for the search clock.')
    pop = configs.PopulationConfig(n=xy.shape[1])
    motion = configs.InterfaceConfig(
        random_c0=False, speed_um_per_s=speed, angle_rad_per_s=0, random_hd_sign=False,
    )
    sim = interface.EnvAifInterface2D(env, cfg, motion, clock, pop)
    sim.agent_xy[:] = xy
    sim.rng = np.random.default_rng(seed)
    sim.agent_hd[:] = sim.rng.uniform(-np.pi, np.pi, pop.n)
    levels, index = np.unique(sim.get_s(), return_inverse=True)
    states, rates = constant_response(cfg, levels, clock.dt)
    phases = sim.rng.integers(len(states), size=pop.n)
    sim.agent.state[:] = states[phases, :, index].T
    return sim, rates[index]


def start_gradient(env, cfg, clock, xy):
    """Start deterministic gradient trials at the given (2, n) positions."""
    pop = configs.PopulationConfig(n=xy.shape[1])
    motion = configs.GdInterfaceConfig(random_c0=False)
    sim = interface.EnvGdInterface2D(env, cfg, motion, clock, pop)
    sim.agent_xy[:] = xy
    return sim


def axial_moments(field: configs.Axial, time, x0, mobility, diffusion):
    """Mean and variance for constant-coefficient drift–diffusion without walls."""
    time = np.asarray(time)
    decay = mobility * field.curvature
    if decay == 0:
        return x0 + mobility * field.slope * time, 2 * diffusion * time
    equilibrium = field.slope / field.curvature
    mean = equilibrium + (x0 - equilibrium) * np.exp(-decay * time)
    variance = -diffusion * np.expm1(-2 * decay * time) / decay
    return mean, variance
