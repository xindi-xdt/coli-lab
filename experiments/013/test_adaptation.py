"""Check controller dispatch, adapted starts and the timing of feedback."""

import unittest

import numpy as np

from utils import configs, environment, interface, optimizer
from utils.chemotaxis import ExponentialRamp, adaptation_step


MODELS = ((configs.AIF1, optimizer.AIF1),
          (configs.AIF2, optimizer.AIF2),
          (configs.AIF3, optimizer.AIF3))


class AdaptationTests(unittest.TestCase):
    def test_factory_and_two_updates(self):
        """Use unequal baselines and a non-default set point to distinguish the laws."""
        start = np.array([0.25, 3.5, 100.])
        clock = configs.TimeConfig(dt=.001)
        for config, model in MODELS:
            with self.subTest(model=model.__name__):
                cfg = config(N=len(start))
                cfg.i_st = .4
                agent = optimizer.assemble_optimizer(cfg, clock)
                self.assertIs(type(agent), model)
                agent._initialize(start)
                k = agent.get_k()
                np.testing.assert_allclose(agent.get_i(), cfg.i_st)
                np.testing.assert_allclose(agent.get_v(), cfg.k1 * cfg.i_st + cfg.v_eqm)
                np.testing.assert_allclose(agent.get_vs(), 0.)

                # Both derivatives use the new input and the pre-step K.
                s = start + .1
                if model is optimizer.AIF3:
                    np.testing.assert_allclose(k, start + cfg.i_st)
                    activity = k - s
                else:
                    activity = 1 / (1 + (s / k) ** cfg.m)
                agent.step(s)
                np.testing.assert_allclose(agent.get_i(), activity)
                voltage = cfg.v_reset + clock.dt * (cfg.v_eqm - cfg.v_reset + cfg.k1 * activity)
                np.testing.assert_allclose(agent.get_v(), voltage)
                dk = cfg.c * (cfg.i_st - activity)
                if model is optimizer.AIF1:
                    dk *= k
                np.testing.assert_allclose(agent.get_k() - k, clock.dt * dk, atol=1e-14)

                new_k = agent.get_k()
                agent.step(start)
                if model is optimizer.AIF3:
                    expected = new_k - start
                else:
                    expected = 1 / (1 + (start / new_k) ** cfg.m)
                np.testing.assert_allclose(agent.get_i(), expected)

    def test_spatial_interfaces_start_adapted(self):
        clock = configs.TimeConfig()
        motion = configs.InterfaceConfig(random_c0=False, speed_um_per_s=10, random_hd_sign=True)
        slab = environment.Slab(level=3.5)
        disk = environment.Axial(configs.Axial(s_max=5, offset=3.5, slope=.01))
        for config, model in MODELS:
            cfg = config(N=3)
            for sim in (interface.Interface1D(slab, cfg, motion, clock),
                        interface.EnvAifInterface2D(disk, cfg, motion, clock)):
                with self.subTest(model=model.__name__, interface=type(sim).__name__):
                    self.assertIs(type(sim.agent), model)
                    np.testing.assert_allclose(sim.agent.get_i(), cfg.i_st)
                    sim.step()
                    np.testing.assert_allclose(sim.agent.get_i(), cfg.i_st)
                    self.assertTrue(sim.agent.get_cw().all())

    def test_flat_input_stays_adapted(self):
        for config, model in MODELS:
            cfg = config(N=1)
            time, k, activity = adaptation_step(cfg, [0.01, 1., 100.], 0., duration=0.01)
            self.assertEqual(cfg.N, 1)
            self.assertEqual(k.shape, (len(time), 3))
            expected = np.array([0.01, 1., 100.])
            if model is optimizer.AIF3:
                expected += cfg.i_st
            np.testing.assert_allclose(k, np.broadcast_to(expected, k.shape))
            np.testing.assert_allclose(activity, cfg.i_st)

    def test_same_sensor_but_different_integrators(self):
        levels = np.array([0.01, 1., 100.])
        dt = 0.001
        for cfg in (configs.AIF1(N=1), configs.AIF2(N=1)):
            _, k, activity = adaptation_step(cfg, levels, 0.1, duration=0.2, dt=dt)
            np.testing.assert_allclose(k[0], levels)
            np.testing.assert_allclose(activity[1:], 1 / (1 + ((levels + 0.1) / k[:-1])**cfg.m))
            update = dt * cfg.c * (cfg.i_st - activity[1:])
            if isinstance(cfg, configs.AIF1):
                update *= k[:-1]
            np.testing.assert_allclose(np.diff(k, axis=0), update, atol=1e-14)

    def test_zero_is_not_an_adapted_start(self):
        with self.assertRaises(ValueError):
            adaptation_step(configs.AIF2(N=1), 0., 0.1, duration=0.01)


class ConcentrationTests(unittest.TestCase):
    def setUp(self):
        self.clock = configs.TimeConfig()
        self.motion = configs.InterfaceConfig(random_c0=False, speed_um_per_s=10, random_hd_sign=True)

    def test_hill_sensor_checks_whole_field_before_sensing(self):
        fields = (environment.Slope(s0=0), environment.Slope.from_endpoints(r_um=100, s0=1, s1=0),
                  environment.SlopeSlab(s0=0), environment.Dot(), environment.SpikeSlab(),
                  environment.Exponential(), environment.Slab(level=0))
        for env in fields:
            self.assertEqual(env.s_min, 0)
            for config in (configs.AIF1, configs.AIF2):
                with self.subTest(field=env.name, controller=config.__name__):
                    with self.assertRaisesRegex(ValueError, config.__name__ + ".*s_min=0"):
                        interface.Interface1D(env, config(N=2), self.motion, self.clock, x0=env.midpoint)

    def test_floor_is_only_applied_to_measurements(self):
        for noise in (False, True):
            self.motion.noise = noise
            self.motion.noise_sd = 0
            for env in (environment.Dot(), environment.Slab(level=0), environment.SlopeSlab(s0=0)):
                sim = interface.Interface1D(env, configs.AIF3(N=2), self.motion, self.clock)
                np.testing.assert_array_equal(sim.get_s(), 0.)
                np.testing.assert_array_equal(sim.sense(), env.S_BASE)
                sim.advance()
                np.testing.assert_array_equal(sim.get_s(), 0.)

    def test_positive_fields_including_sub_floor_values(self):
        base = environment.Environment.S_BASE
        for env, minimum in ((environment.Slope(s0=base), base),
                             (environment.Exponential(s0=base / 2), base / 2),
                             (environment.Jump(), .5)):
            self.assertEqual(env.s_min, minimum)
            for config in (configs.AIF1, configs.AIF2):
                sim = interface.Interface1D(env, config(N=1), self.motion, self.clock)
                self.assertEqual(sim.get_s()[0], minimum)
                self.assertEqual(sim.sense()[0], max(minimum, base))

    def test_disk_minimum_including_interior_extrema(self):
        fields = (environment.Linear(configs.Linear(s_max=1)),
                  environment.Quadratic(configs.Quadratic(s_max=1)),
                  environment.Axial(configs.Axial(s_max=3, offset=1, slope=2, curvature=-2)))
        for env in fields:
            self.assertEqual(env.s_min, 0)
            for config in (configs.AIF1, configs.AIF2):
                with self.assertRaisesRegex(ValueError, "s_min=0"):
                    interface.EnvAifInterface2D(env, config(N=1), self.motion, self.clock)
            sim = interface.EnvAifInterface2D(env, configs.AIF3(N=1), self.motion, self.clock)
            sim.agent_xy[:] = 0
            if isinstance(env, environment.Linear):
                sim.agent_xy[0] = env.r
            elif isinstance(env, environment.Axial):
                sim.agent_xy[0] = -1
            self.assertEqual(sim.get_s()[0], 0.)
            self.assertEqual(sim.sense()[0], env.S_BASE)

        gaussian = environment.Gaussian(configs.Gaussian(s_max=2, width=.5))
        self.assertAlmostEqual(gaussian.s_min, 2 * np.exp(-2))
        ramp = ExponentialRamp(base=2, g=-.1, radius=10)
        self.assertAlmostEqual(ramp.s_min, 2 * np.exp(-1))
