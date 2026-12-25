"""Run with python -m unittest discover -s experiments/011 from the root."""

from importlib import import_module
import unittest

import numpy as np
import pandas as pd

from utils import chemotaxis, configs

run = import_module('experiments.011.run')


class BenchmarkTests(unittest.TestCase):
    def test_gradients_and_floor(self):
        xy = np.array([[12., -75.], [-9., 50.]])
        for _, _, env, _ in run.conditions():
            for i, delta in enumerate(1e-3 * np.eye(2)):
                diff = env.get_s(xy + delta[:, None]) - env.get_s(xy - delta[:, None])
                np.testing.assert_allclose(env.get_grad(xy)[i], diff / 0.002, atol=1e-10)
        with self.assertRaises(ValueError):
            chemotaxis.ExponentialRamp(1, 1, 600)

    def test_gradient_paths(self):
        times = np.array([0., 0.5, 1.])
        g = -run.G
        lr = 100
        env = chemotaxis.ExponentialRamp(2, g, run.RADIUS)
        dx, _ = run.gradient_path(env, 0, lr, times, log=True)
        np.testing.assert_allclose(dx, times * lr * g)
        raw, _ = run.gradient_path(env, 0, lr, [run.CLOCK.dt], log=False)
        np.testing.assert_allclose(raw, [run.CLOCK.dt * lr * 2 * g])
        _, _, peak, x0 = list(run.conditions())[-1]
        dx, _ = run.gradient_path(peak, x0, lr, times, log=True)
        expected = x0 * (1 - lr * run.CLOCK.dt / 150**2)**(times / run.CLOCK.dt)
        np.testing.assert_allclose(x0 + dx, expected)

    def test_initial_adaptation_and_spike_count(self):
        env = chemotaxis.ExponentialRamp(0.25, run.G, run.RADIUS)
        xy = np.array([[0., 10., -15.], [0., 0., 0.]])
        sim = chemotaxis.start_bacteria(
            env, run.CONTROLLER, run.LIF, run.CLOCK, xy, speed=0, seed=9,
        )
        np.testing.assert_allclose(sim.agent.get_k(), env.get_s(xy))
        np.testing.assert_allclose(sim.agent.get_i(), 0.5)
        np.testing.assert_array_equal(sim.tumble_memory, sim.agent.get_cw())
        # A spike occurs in each of the first two agents. Only one enters CW.
        sim.agent.motors.state[:] = [[0, 0.1, -1], [0, 0.5, 0]]
        sim.tumble_memory[:] = sim.agent.get_cw()
        spikes, onsets, cw = chemotaxis.advance_lif_bin(sim, 5)
        np.testing.assert_array_equal(spikes, [1, 1, 0])
        np.testing.assert_array_equal(onsets, [1, 0, 0])
        np.testing.assert_array_equal(cw, [5, 5, 0])

    def test_scale_invariance_with_matched_randomness(self):
        def sample(base):
            env = chemotaxis.ExponentialRamp(base, run.G, run.RADIUS)
            return run.population(env, 0, 1, n=128, clock=configs.TimeConfig(t=3, dt=0.005))

        a, events_a = sample(0.25)
        b, events_b = sample(4)
        self.assertEqual(events_a, events_b)
        pd.testing.assert_frame_equal(a[['dx', 'dy', 'sd_x']], b[['dx', 'dy', 'sd_x']])
        np.testing.assert_allclose(16 * a.mean_s, b.mean_s)

    def test_held_out_scores_exclude_fit(self):
        cases = pd.DataFrame(dict(test=['fit', 'ramp', 'peak', 'scale', 'slope'],
                                  dx=[500, 1, -2, 4, 8], log_dx=[0, 1, -2, 4, 8],
                                  raw_dx=[0, 0, 0, 0, 0]))
        scores = run.scores(cases)
        np.testing.assert_allclose(scores[scores.gd == 'log'].relative, 0)
        np.testing.assert_allclose(scores[scores.gd == 'raw'].relative, 1)


if __name__ == '__main__':
    unittest.main()
