import numpy as np

from . import optimizer, environment, configs
from .helper import cart_to_pol, pol_to_cart

class Interface:
    def __init__(self, env, if_cfg, t_cfg, p_cfg=None):
        self.config = if_cfg
        self.N = p_cfg.n if p_cfg is not None else 1
        self.env = env
        self.unit = t_cfg.unit
        self.dt = t_cfg.dt
        self.rng = np.random.default_rng(seed=0)


    def get_data(self):
        raise NotImplementedError

    def get_s(self):
        raise NotImplementedError

    def bound(self):
        raise NotImplementedError


class Interface1D(Interface):
    def __init__(self, env: environment.OneDimension, b_cfg, m_cfg, if_cfg, t_cfg, p_cfg=None):
        super().__init__(env, if_cfg, t_cfg, p_cfg)
        self.agent_x = np.array([np.nan])
        self.agent_hd = np.array([np.nan])

        dt_seconds = self.dt / 1000 if self.unit == 'ms' else self.dt
        self.speed = self.config.speed_um_per_s * dt_seconds

        # Initialize
        self.agent_x = np.zeros((self.N,), dtype=float)
        self.agent_hd = self.rng.choice([-1, 1], size=self.N, p=[0.5, 0.5])
        s0 = self.get_s()
        self.agent = optimizer.assemble_optimizer(p_cfg, b_cfg, m_cfg, t_cfg)
        self.agent._initialize(s0)

        self.tumble_memory = np.zeros((self.N,), dtype=bool)

    def get_data(self):
        return self.get_s(), self.agent_x.copy()

    def get_s(self):
        return self.env.get_s(self.agent_x)

    def bound(self):
        self.agent_x = np.clip(self.agent_x, 0, self.env.x)

    def step(self):
        self.agent.step(self.get_s())

        agent_cw = self.agent.get_cw()

        # For those that are not tumbling, move along head_dir at v=self.speed.
        head_dir = self.agent_hd[~agent_cw]
        self.agent_x[~agent_cw] += head_dir * self.speed

        # Environment enforces spatial constraints
        self.bound()

        # Find the ones that just started a tumble: now cw, prev ccw, flip the head direction
        cw_start = agent_cw * (~self.tumble_memory)
        n_start = cw_start.sum()
        # hd = self.rng.choice([-1, 1], size=n_start, p=[0.5, 0.5])
        hd = -1 # When cw_start, hd direction flips.
        self.agent_hd[cw_start] = self.agent_hd[cw_start] * hd


        # Update memory
        self.tumble_memory = agent_cw.copy()

        return self.get_data()

class Interface2D(Interface):
    def __init__(self,
                 env: environment.TwoDimension,
                 if_cfg: configs.InterfaceConfig,
                 t_cfg: configs.TimeConfig,
                 p_cfg: configs.PopulationConfig):
        super().__init__(env, if_cfg, t_cfg, p_cfg)

        self.agent_xy = np.array([np.nan])  # TODO

    def get_data(self):
        return self.get_s(), self.agent_xy.copy()

    def get_s(self):
        return self.env.get_s(self.agent_xy)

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

        k_out = 0.3

        if not self.config.random_c0:
            c[0] = k_out * r
            c[1] = -np.pi * 3 / 4
            return pol_to_cart(c), hd
        else:
            r_random = r * np.sqrt(np.random.uniform(0, 1, self.N))
            theta_random = np.random.uniform(-np.pi, np.pi, (self.N,))
            c[0] = r_random
            c[1] = theta_random
            hd = np.random.uniform(-np.pi, np.pi, (self.N,))
            return pol_to_cart(c), hd


class EnvAifInterface2D(Interface2D):
    def __init__(self, env: environment.TwoDimension, o_cfg, if_cfg, t_cfg, p_cfg=None):
        super().__init__(env, if_cfg, t_cfg, p_cfg)

        dt_seconds = self.dt / 1000 if self.unit == 'ms' else self.dt
        self.speed = self.config.speed_um_per_s * dt_seconds
        # Initialize
        self.agent_xy, self.agent_hd = self._initialize()  # Agent xy coordinate, agent head orientation (rad)

        self.agent = optimizer.assemble_optimizer(p_cfg, o_cfg, None, t_cfg)

        self.tumble_memory = np.zeros((self.N,), dtype=bool)

    def step(self):
        self.agent.step(-(self.get_s() - 0.5) * 2)
        agent_cw = self.agent.get_cw()

        head_dir = self.agent_hd[~agent_cw]
        self.agent_xy[0][~agent_cw] += np.cos(head_dir) * self.speed
        self.agent_xy[1][~agent_cw] += np.sin(head_dir) * self.speed

        self.bound()
        cw_start = agent_cw * (~self.tumble_memory)
        n_start = cw_start.sum()

        hd = self.rng.uniform(-np.pi, np.pi, size=n_start)
        self.agent_hd[cw_start] += hd

        self.agent_hd[cw_start] %= 2 * np.pi
        self.tumble_memory = agent_cw.copy()
        s = self.get_s()

        return s, self.agent_xy.copy()


class EnvBacInterface2D(Interface2D):
    def __init__(self, env: environment.TwoDimension, b_cfg, if_cfg, m_cfg, t_cfg, p_cfg=None):
        """
        Default: angle_increment = 20 rad/s, speed = 25 um/s

        """
        super().__init__(env, if_cfg, t_cfg, p_cfg)

        speed = self.config.speed_um_per_s
        if self.unit == 's':
            # self.d_theta = np.ones(self.N, dtype=np.float64) * rad * self.dt
            self.speed = speed * self.dt
        elif self.unit == 'ms':
            # self.d_theta = rad * self.dt * 0.001
            self.speed = speed * self.dt * 0.001

        # Initialize
        self.agent_xy, self.agent_hd = self._initialize()  # Agent xy coordinate, agent head orientation (rad)
        s0 = self.get_s()

        b = optimizer.assemble_optimizer(p_cfg, b_cfg, m_cfg, t_cfg)

        b._initialize(s0)
        self.agent = b

        self.tumble_memory = np.zeros((self.N,), dtype=bool)

    def step(self):
        """Advance the simulation and return the new attractant and positions."""
        self.advance()
        return self.get_data()

    def advance(self):
        """Advance the motor and position by one time step."""
        # Agent updates its own state
        self.agent.step(self.get_s())

        agent_cw = self.agent.get_cw()

        # For those that are tumbling, increment hd by d_theta
        # self.agent_hd[agent_cw] += self.d_theta[agent_cw]

        # For those that are not tumbling, move along head_dir at v=self.speed
        head_dir = self.agent_hd[~agent_cw]
        self.agent_xy[0][~agent_cw] += np.cos(head_dir) * self.speed
        self.agent_xy[1][~agent_cw] += np.sin(head_dir) * self.speed

        # Environment enforces spatial constraints
        self.bound()

        # Find the ones that just started a tumble: now cw, prev ccw
        cw_start = agent_cw * (~self.tumble_memory)
        n_start = cw_start.sum()
        # V2: Angle is normal distribution, mean=120 deg, sd = 30 deg
        # hd_abs = self.rng.normal(loc=2 * np.pi / 3, scale=np.pi / 6, size=n_start)
        # hd_sign = self.rng.choice([-1, 1], size=n_start)

        # V3: Angle is uniform distribution, -180 to 180 deg.
        hd = self.rng.uniform(-np.pi, np.pi, size=n_start)
        self.agent_hd[cw_start] += hd

        # self.agent_hd[cw_start] += hd_abs * hd_sign # V2
        self.agent_hd[cw_start] %= 2 * np.pi

        # Update memory
        self.tumble_memory = agent_cw.copy()


class EnvGdInterface2D(Interface2D):
    def __init__(self, env: environment.TwoDimension, o_cfg, if_cfg, t_cfg, p_cfg=None):
        """

        :param env:
        :param o_cfg:
        :param if_cfg:
        :param t_cfg:
        :param p_cfg:
        """
        super().__init__(env, if_cfg, t_cfg, p_cfg)

        self.agent_xy = self._initialize()  # Agent xy coordinate, agent head direction (rad)

        gd = optimizer.GradientDescent(p_cfg, o_cfg, t_cfg)

        # gd._initialize(s0)
        self.agent = gd

        self.tumble_memory = np.zeros((self.N,), dtype=bool)
        self.turn_cw = self.rng.integers(0, 2, size=self.N, dtype=bool)

    def step(self):
        """
        At each step, interface gets stimulus s from environment, feeds into agent, and gets agent's motor cw state.
        If cw is True, then bacteria tumbles. Tumble: agent angle += 1 deg per 0.001 s.
        If cw is False, then bacteria runs. Run: agent moves along its angle with speed 25 um/s.

        :return:
        """
        # Agent updates its own state
        grad = self.env.get_grad(self.agent_xy)
        d_xy = self.agent.step(grad)

        self.agent_xy += d_xy
        #
        # self.agent_xy[0] += d_xy[0]
        # self.agent_xy[1] += d_xy[1]

        # Environment enforces spatial constraints
        self.bound()

        return self.get_data()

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
