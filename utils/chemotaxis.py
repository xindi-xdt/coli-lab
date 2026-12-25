"""Closed-loop Bacteria + LIF trials on positive attractant fields."""

import numpy as np

from . import configs, environment, interface, motor


class ExponentialRamp(environment.Circle):
    """S(x, y) = base * exp(g * x), with constant log gradient (g, 0)."""

    def __init__(self, base, g, radius):
        if base * np.exp(-abs(g) * radius) <= self.S_BASE:
            raise ValueError("The concentration floor would flatten the ramp.")
        super().__init__(configs.EnvironmentConfig(
            r_um=radius, s_max=base * np.exp(abs(g) * radius),
        ))
        self.base = base
        self.g = g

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
    sim.agent._initialize(sim.get_s())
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
