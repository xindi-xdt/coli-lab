import numpy as np

from . import optimizer, environment
from .helper import cart_to_pol, pol_to_cart


class EnvBacInterface:
    def __init__(self, env: environment.Environment, b_cfg, if_cfg, m_cfg, t_cfg, p_cfg=None):
        """
        Default: angle_increment = 20 rad/s, speed = 25 um/s
        :param env:
        :param agent:
        """
        self.config = if_cfg

        self.N = p_cfg.n if p_cfg is not None else 1
        self.env = env

        self.unit = t_cfg.unit
        self.dt = t_cfg.dt


        rad = self.config.angle_rad_per_s
        speed = self.config.speed_um_per_s
        if self.unit == 's':
            self.d_theta = np.ones(self.N, dtype=np.float64) * rad * self.dt
            self.speed = speed * self.dt
        elif self.unit == 'ms':
            self.d_theta = rad * self.dt * 0.001
            self.speed = speed * self.dt * 0.001

        self.agent_xy, self.agent_hd = self._initialize()  # Agent xy coordinate, agent head direction (rad)
        s0 = self.get_s()

        b = optimizer.assemble_optimizer(p_cfg, b_cfg, m_cfg, t_cfg)

        b._initialize(s0)
        self.agent = b



        self.tumble_memory = np.zeros((self.N,), dtype=bool)
        self.rng = np.random.default_rng()
        self.turn_cw = self.rng.integers(0, 2, size=self.N, dtype=bool)


    def get_s(self):
        return self.env.get_s(self.agent_xy)

    def step(self):
        """
        At each step, interface gets stimulus s from environment, feeds into agent, and gets agent's motor cw state.
        If cw is True, then bacteria tumbles. Tumble: agent angle += 1 deg per 0.001 s.
        If cw is False, then bacteria runs. Run: agent moves along its angle with speed 25 um/s.

        :return:
        """
        s = self.get_s()

        # Agent updates its own state
        self.agent.step(s)

        agent_cw = self.agent.get_cw()

        self.agent_hd[agent_cw] += self.d_theta[agent_cw]

        head_dir = self.agent_hd[~agent_cw]
        self.agent_xy[0][~agent_cw] += np.cos(head_dir) * self.speed
        self.agent_xy[1][~agent_cw] += np.sin(head_dir) * self.speed

        # Environment enforces spatial constraints
        self.bound()

        if self.config.random_hd_sign:
            # Tumble memory
            # Find the ones that ended a tumble: now ccw, prev cw
            cw_end = ~agent_cw * self.tumble_memory

            # For the ones that ended a tumble, update d_theta (default: + / ccw)
            n_cw_end = cw_end.sum() # TODO: clean
            self.d_theta[cw_end] = self.d_theta[cw_end] * self.rng.choice([-1, 1], size=n_cw_end)
            # Update memory
            self.tumble_memory = agent_cw.copy()

        return s, self.agent_xy.copy()

    def bound(self):
        r = self.env.r
        a_r, a_theta = cart_to_pol(self.agent_xy)
        a_r_clipped = np.clip(a_r, 0, r)

        self.agent_xy = pol_to_cart(np.array([a_r_clipped, a_theta]))

    def _initialize(self):
        """
        Initialize the bacteria at (0.7 * r, -3pi/4) of the env. env is a round dish, with r=env
        rad=0 is east.
        :return:
        """
        r = self.env.r
        c = np.zeros((2, self.N))
        hd = np.zeros(self.N, )

        k_out = 0.7

        if not self.config.random_c0:
            c[0] = k_out * r
            c[1] = -np.pi * 3 / 4
            return pol_to_cart(c), hd
        else:
            # r_random = np.random.uniform(r * k_out, r, (self.N,))
            # r_random = r_random * np.random.choice([-1, 1]) # Don't remove - ring structure
            r_random = np.random.uniform(-r, r, (self.N,))
            theta_random = np.random.uniform(-np.pi, np.pi, (self.N,))
            c[0] = r_random
            c[1] = theta_random
            hd = np.random.uniform(-np.pi, np.pi, (self.N,))
            return pol_to_cart(c), hd


class EnvGdInterface:
    def __init__(self, env: environment.Environment, o_cfg, if_cfg, t_cfg, p_cfg=None):
        """

        :param env:
        :param o_cfg:
        :param if_cfg:
        :param t_cfg:
        :param p_cfg:
        """
        self.config = if_cfg

        self.N = p_cfg.n if p_cfg is not None else 1
        self.env = env

        self.unit = t_cfg.unit
        self.dt = t_cfg.dt

        self.agent_xy = self._initialize()  # Agent xy coordinate, agent head direction (rad)
        # s0 = self.get_s()

        gd = optimizer.GradientDescent(p_cfg, o_cfg, t_cfg)

        # gd._initialize(s0)
        self.agent = gd

        self.tumble_memory = np.zeros((self.N,), dtype=bool)
        self.rng = np.random.default_rng()
        self.turn_cw = self.rng.integers(0, 2, size=self.N, dtype=bool)

    def get_s(self):
        return self.env.get_s(self.agent_xy)

    def step(self):
        """
        At each step, interface gets stimulus s from environment, feeds into agent, and gets agent's motor cw state.
        If cw is True, then bacteria tumbles. Tumble: agent angle += 1 deg per 0.001 s.
        If cw is False, then bacteria runs. Run: agent moves along its angle with speed 25 um/s.

        :return:
        """
        s = self.get_s()

        # Agent updates its own state
        grad = self.env.get_grad(self.agent_xy)
        d_xy = self.agent.step(grad)

        self.agent_xy += d_xy
        #
        # self.agent_xy[0] += d_xy[0]
        # self.agent_xy[1] += d_xy[1]

        # Environment enforces spatial constraints
        self.bound()

        return s, self.agent_xy.copy()

    def bound(self):
        r = self.env.r
        a_r, a_theta = cart_to_pol(self.agent_xy)
        a_r_clipped = np.clip(a_r, 0, r)

        self.agent_xy = pol_to_cart(np.array([a_r_clipped, a_theta]))

    def _initialize(self):
        """
        Initialize the bacteria at (0.7 * r, -3pi/4) of the env. env is a round dish, with r=env
        rad=0 is east.
        :return:
        """
        r = self.env.r
        c = np.zeros((2, self.N))
        # hd = np.zeros(self.N, )

        k_out = 0.7

        if not self.config.random_c0:
            c[0] = k_out * r
            c[1] = -np.pi * 3 / 4
            return pol_to_cart(c)
        else:
            # r_random = np.random.uniform(r * k_out, r, (self.N,))
            # r_random = r_random * np.random.choice([-1, 1]) # Don't remove - ring structure
            r_random = np.random.uniform(-r, r, (self.N,))
            theta_random = np.random.uniform(-np.pi, np.pi, (self.N,))
            c[0] = r_random
            c[1] = theta_random
            # hd = np.random.uniform(-np.pi, np.pi, (self.N,))
            return pol_to_cart(c)