"""Regression checks for sensing, recording and the bounded population model."""

import unittest

import numpy as np

from utils import configs, environment, interface
from utils import drift_diffusion as dd


def population(seed=0, noise=False, sd=0.05, *, env=None, x0=0):
    return interface.Interface1D(
        env or environment.Slab(), configs.BacteriaConfig(c=1, n=6, i_st=0.2),
        configs.FitzhughNagumo(tau_v=0.0025, tau_w=0.25, m=3, k=12, w0=-0.2),
        configs.InterfaceConfig(random_c0=False, speed_um_per_s=10, angle_rad_per_s=0,
                                random_hd_sign=False, noise=noise, noise_sd=sd),
        configs.TimeConfig(), configs.PopulationConfig(n=16), seed=seed, x0=x0,
    )


class SensorTests(unittest.TestCase):
    def test_interior_start(self):
        env = environment.Slope(r_um=400, s_max=4)
        np.testing.assert_allclose(env.get_s(np.array([0, 100, 200, 400])), [0, 1, 2, 4])
        sim = population(env=env, x0=100)
        np.testing.assert_array_equal(sim.agent_x, 100)
        np.testing.assert_allclose(sim.agent.get_k(), 0.25**(1/6))
        with self.assertRaises(ValueError):
            population(env=env, x0=401)

    def test_clean_by_default(self):
        sim = population()
        np.testing.assert_array_equal(sim.sense(), sim.get_s())
        np.testing.assert_array_equal(sim.step()[0], np.full(sim.N, 0.5))

    def test_noise_reaches_controller_without_changing_recordings(self):
        sim = population(noise=True)
        other = population(noise=True)
        sim.get_data()
        sim.get_s()
        sensed = other.sense()
        self.assertGreater(sensed.std(), 0)
        self.assertFalse(np.array_equal(sensed, population(1, noise=True).sense()))
        k = sim.agent.state.copy()
        s, _ = sim.step()
        np.testing.assert_allclose(sim.agent.get_i(), 1 / (1 + (sensed / k)**6))
        np.testing.assert_array_equal(s, np.full(sim.N, 0.5))

    def test_limits_and_sampling(self):
        sim = population(noise=True, sd=10)
        sensed = sim.sense()
        self.assertEqual(sensed.min(), sim.env.S_BASE)
        self.assertEqual(sensed.max(), sim.env.s_max)
        time, x = dd.record_positions(sim, 0.01, 0.005)
        np.testing.assert_allclose(time, [0, 0.005, 0.01])
        self.assertEqual(x.shape, (3, sim.N))
        np.testing.assert_array_equal(x[-1], sim.agent_x)


class TransportTests(unittest.TestCase):
    def test_interior_log_drift(self):
        edges = np.linspace(0, 400, 1601)
        centers = (edges[1:] + edges[:-1]) / 2
        mass = dd.cell_masses(np.arange(5), edges, 100 / edges[1:-1], 2, x0=100)
        np.testing.assert_allclose(mass.sum(axis=1), 1, atol=1e-10)
        self.assertGreaterEqual(mass.min(), -1e-12)
        self.assertAlmostEqual(mass[0] @ centers, 100)
        self.assertGreater(mass[-1] @ centers, 100)

    def test_mass_and_steady_state(self):
        edges = np.linspace(0, 5, 21)
        for v in [-1, 0, 1]:
            mass = dd.cell_masses([0, 100], edges, v, 1)
            self.assertTrue((mass >= 0).all())
            np.testing.assert_allclose(mass.sum(axis=1), 1)
            np.testing.assert_allclose(mass[-1], dd.equilibrium_masses(edges, v, 1))
        np.testing.assert_allclose(dd.equilibrium_masses(edges, 0, 1), 1 / 20)

    def test_recover_parameters(self):
        time = np.arange(11)
        edges = np.linspace(0, 20, 41)
        mass = dd.cell_masses(time, edges, 1.5, 2.5)
        np.testing.assert_allclose(dd.fit_transport(time, edges, mass), [1.5, 2.5], rtol=1e-5)
        flat = dd.cell_masses(time, edges, 0, 2.5)
        np.testing.assert_allclose(dd.fit_transport(time, edges, flat, zero_drift=True), [0, 2.5])

    def test_wall_hits_are_counted(self):
        x = np.array([[0, 0, 0], [0, 1, 2]])
        np.testing.assert_allclose(dd.empirical_masses(x, [0, 1, 2]), [[1, 0], [1/3, 2/3]])
