"""Run from the project root with python -m unittest discover -s experiments/008."""

import unittest
from dataclasses import replace
from importlib import import_module

import numpy as np

from utils import configs, environment, search

run = import_module('experiments.008.run')


class SearchTests(unittest.TestCase):
    def test_analytic_gradients(self):
        xy = np.array([[-25, 0, 48], [6, 0, -3]], dtype=float)
        axial = configs.Axial(s_max=1, offset=0.5, slope=0.002, curvature=4e-5)
        for cfg in (axial, run.PEAKS):
            env = environment.build_env(cfg)
            for i, delta in enumerate(1e-4 * np.eye(2)):
                ds = env.get_s(xy + delta[:, None]) - env.get_s(xy - delta[:, None])
                np.testing.assert_allclose(env.get_grad(xy)[i], ds / 2e-4, atol=1e-9)

    def test_slab_and_peak_boundaries(self):
        env = environment.build_env(run.PEAKS)
        xy = run.positions([-40, -6, 0, 22, 40], 1)
        np.testing.assert_allclose(env.get_s(xy), [0.55, 0.1, 0.1, 0.1, 1])
        np.testing.assert_array_equal(env.get_grad(xy), np.zeros_like(xy))
        with self.assertRaises(ValueError):
            environment.build_env(replace(run.PEAKS, global_x=5))

    def test_gradient_sign_and_stationary_slab(self):
        cfg = configs.GradientDescent(lr=500, d_step=0)
        sim = search.start_gradient(environment.build_env(run.PEAKS), cfg,
                                    configs.TimeConfig(dt=0.01), run.positions([-25, 0, 48], 1))
        before = sim.get_s()
        after, xy = sim.step()
        self.assertEqual(xy[0, 1], 0)
        self.assertTrue(np.all(after[[0, 2]] > before[[0, 2]]))

    def test_no_sensing_control(self):
        cfg = configs.AdaptiveIntegrateFire(k=0, f_target=4)
        states, rates = search.constant_response(cfg, [0.1, 1], 0.01, settle_s=1, sample_s=5)
        np.testing.assert_array_equal(states[:, :, 0], states[:, :, 1])
        self.assertEqual(rates[0], rates[1])
        self.assertGreater(rates[0], 0)

    def test_axial_moments(self):
        ramp = configs.Axial(s_max=1, offset=0.5, slope=0.004)
        mean, var = search.axial_moments(ramp, [0, 2], 0, 100, 3)
        np.testing.assert_allclose(mean, [0, 0.8])
        np.testing.assert_allclose(var, [0, 12])
        quad = replace(ramp, slope=0, curvature=8e-5)
        mean, var = search.axial_moments(quad, [0, 10], -35, 1000, 2)
        np.testing.assert_allclose(mean, [-35, -35 * np.exp(-0.8)])
        np.testing.assert_allclose(var, [0, 25 * (1 - np.exp(-1.6))])

    def test_first_exit_and_returns(self):
        # A trajectory exits the high peak, returns to its core, then leaves again.
        class Path:
            N = 1
            xs = iter([40, 58, 40, 60])

            def step(self):
                return None, run.positions([next(self.xs)], 1)

            def get_s(self):
                return np.array([0.1])

        outcomes = run.peak_outcomes(Path(), configs.TimeConfig(t=4, dt=1))
        self.assertEqual(outcomes['global_residence_s'][0], 2)
        self.assertEqual(outcomes['core_fraction'][0], 0.5)
