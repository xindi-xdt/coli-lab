import numpy as np

from . import bacterium, environment, motor


# def pol_to_cart(c):
#     """Convert cartesian to polar coordinates"""
#     r, theta = c
#
#     return r * np.cos(theta), r * np.sin(theta)
#
#
# def cart_to_pol(c):
#     """Convert polar to cartesian coordinates"""
#     x, y = c
#     return np.hypot(x, y), np.arctan2(y, x)

def pol_to_cart(c: np.ndarray):
    """Convert cartesian to polar coordinates"""
    r = c[0]  # n,
    theta = c[1]  # n,

    return np.array([r * np.cos(theta), r * np.sin(theta)])


def cart_to_pol(c):
    """Convert polar to cartesian coordinates"""
    x = c[0]
    y = c[1]

    return np.array((np.hypot(x, y), np.arctan2(y, x)))


# @dataclass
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
            self.d_theta = rad * self.dt
            self.speed = speed * self.dt
        elif self.unit == 'ms':
            self.d_theta = rad * self.dt * 0.001
            self.speed = speed * self.dt * 0.001

        self.agent_xy, self.agent_hd = self._initialize()  # Agent xy coordinate, agent head direction (rad)
        s0 = self.get_s()

        b = bacterium.Bacteria(p_cfg, b_cfg, m_cfg, t_cfg)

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

        self.agent_hd[agent_cw] += self.d_theta

        head_dir = self.agent_hd[~agent_cw]
        self.agent_xy[0][~agent_cw] += np.cos(head_dir) * self.speed
        self.agent_xy[1][~agent_cw] += np.sin(head_dir) * self.speed

        # Environment enforces spatial constraints
        self.bound()

        if self.config.head_dir_random:
            # Tumble memory
            # Find the ones that ended a tumble: now ccw, prev cw
            cw_end = not agent_cw and self.tumble_memory

            # For the ones that ended a tumble, update turn_cw (default: ccw)
            # n_cw_end = cw_end.sum() # TODO: clean
            self.turn_cw[cw_end] = self.rng.integers(0, 2, size=self.N, dtype=bool)[cw_end]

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

        if not self.config.random:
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

    def get_initial_s(self):
        return


class EnvBacInterface2:
    """New interface: deals with multiple agents, actually class bacteria"""

    def __init__(self, env: environment.Environment, agents: list[bacterium.Bacterium], itf_cfg):
        """
        Default: angle_increment = 1000 deg/s, speed = 25 um/s
        Bacteria state: (n, 1)
        Bacteria motor state: (n, 2)

        :param env:
        :param agents:
        """
        self.config = itf_cfg
        self.env = env
        self.agents = agents
        self.dt = self.agents[0].dt
        self.unit = self.agents[0].unit
        angle = self.config.angle_deg_per_s
        speed = self.config.speed_um_per_s
        if self.unit == 's':
            self.angle_increment = angle * self.dt
            self.speed = speed * self.dt
        elif self.unit == 'ms':
            self.angle_increment = angle * self.dt * 0.001
            self.speed = speed * self.dt * 0.001

        self.a_angle = []
        self.a_coord = []
        for i in range(len(self.agents)):
            self.a_angle.append(0)
            self.a_coord.append(self.initialize_c())

    def step(self):
        """
        At each step, interface gets stimulus s from environment, feeds into agent, and gets agent's motor cw state.
        If cw is True, then bacteria tumbles. Tumble: agent angle += 1 deg per 0.001 s.
        If cw is False, then bacteria runs. Run: agent moves along its angle with speed 25 um/s.

        :return:
        """
        cross_talk = self.config.cross_talk
        ss = []
        for i in range(len(self.agents)):
            r, _ = cart_to_pol(self.a_coord[i])
            s = self.env.get_s(r)
            ss.append(s)

        agents_cw = []

        # Agent updates its own state
        for idx, agent in enumerate(self.agents):

            agent.step(ss[idx])
            agent_cw = agent.motor.get_cw()
            agents_cw.append(agent_cw)
            if agent_cw:
                # Tumble
                self.a_angle[idx] += self.angle_increment  # dt incorporated in increment

            else:
                # Run
                x, y = self.a_coord[idx]
                theta = self.a_angle[idx]
                x += np.cos(theta) * self.speed  # dt incorporated in speed
                y += np.sin(theta) * self.speed
                # print(self.a_coord[idx])
                self.a_coord[idx] = (x, y)

        # Environment enforces spatial constraints
        self.bound()

        return ss, self.a_coord.copy()

    def bound(self):
        r = self.env.r
        for i in range(len(self.agents)):
            a_r, a_theta = cart_to_pol(self.a_coord[i])
            a_r_clipped = np.clip(a_r, 0, r)
            self.a_coord[i] = pol_to_cart((a_r_clipped, a_theta))

    def initialize_c(self):
        """
        Initialize the bacteria at (0.9 * r, -3pi/4) of the env. env is a round dish, with r=env
        rad=0 is east.
        :return:
        """
        r = self.env.r
        if not self.config.random:
            return pol_to_cart((0, -np.pi * 3 / 4))
        else:
            rand_r = np.random.uniform(r / 2, r)
            rand_r = rand_r * np.random.choice([-1, 1])
            rand_theta = np.random.uniform(-np.pi, np.pi)
            return pol_to_cart((rand_r, rand_theta))


class EnvBacInterface3:
    """Interface for multiple bacteria whose neuron motors can communicate."""

    # Avoid a singular inverse-distance weight if two bacteria coincide.
    _MIN_DISTANCE_UM = 1.0
    # FN has no input gain; keep its signed neighbour current perturbative.
    _FN_CROSS_TALK_COEFFICIENT = 0.1

    def __init__(self, env: environment.Environment, agents: list[bacterium.Bacterium], itf_cfg):
        """
        Default: angle_increment = 1000 deg/s, speed = 25 um/s
        Bacteria state: (n, 1)
        Bacteria motor state: (n, 2)

        :param env:
        :param agents:
        """
        self.config = itf_cfg
        self.env = env
        self.agents = agents
        self.dt = self.agents[0].dt
        self.unit = self.agents[0].unit
        angle = self.config.angle_deg_per_s
        speed = self.config.speed_um_per_s
        if self.unit == 's':
            self.angle_increment = angle * self.dt
            self.speed = speed * self.dt
        elif self.unit == 'ms':
            self.angle_increment = angle * self.dt * 0.001
            self.speed = speed * self.dt * 0.001

        self.a_angle = []
        self.a_coord = []
        for i in range(len(self.agents)):
            self.a_angle.append(0)
            self.a_coord.append(self.initialize_c())

    def step(self):
        """
        At each step, interface gets stimulus s from environment, feeds into agent, and gets agent's motor cw state.
        If cw is True, then bacteria tumbles. Tumble: agent angle += 1 deg per 0.001 s.
        If cw is False, then bacteria runs. Run: agent moves along its angle with speed 25 um/s.

        :return:
        """
        cross_talk = self.config.cross_talk
        ss = []
        for i in range(len(self.agents)):
            r, _ = cart_to_pol(self.a_coord[i])
            s = self.env.get_s(r)
            ss.append(s)

        i_syn = self._get_synaptic_inputs() if cross_talk else None
        agents_cw = []

        # Agent updates its own state
        for idx, agent in enumerate(self.agents):
            if isinstance(
                    agent.motor,
                    (motor.LeakyIntegrateFireMotor, motor.FitzhughNagumoMotor),
            ) and cross_talk:
                agent.step(ss[idx], i_syn=i_syn[idx])
            else:
                agent.step(ss[idx])
            agent_cw = agent.motor.get_cw()
            agents_cw.append(agent_cw)
            if agent_cw:
                # Tumble
                self.a_angle[idx] += self.angle_increment  # dt incorporated in increment

            else:
                # Run
                x, y = self.a_coord[idx]
                theta = self.a_angle[idx]
                x += np.cos(theta) * self.speed  # dt incorporated in speed
                y += np.sin(theta) * self.speed
                # print(self.a_coord[idx])
                self.a_coord[idx] = (x, y)

        # Environment enforces spatial constraints
        self.bound()

        return ss, self.a_coord.copy()

    def _get_synaptic_inputs(self):
        """Return synchronous inverse-distance inputs from adjacent neurons.

        With no explicit neighbourhood graph, every other neuron of the same
        motor type is adjacent. LIF uses its filtered spike state and existing
        input gain; FN uses its spike state and an explicit coupling strength::

            LIF: i_syn[i] = sum(state[j, 1] / distance(i, j), j != i)
            FN:  i_syn[i] = 0.1 * sum(state[j, 0] / distance(i, j), j != i)

        Motor states and positions are snapshotted so results do not depend on
        the order in which agents are stepped.
        """
        inputs = np.zeros(len(self.agents), dtype=np.float64)
        positions = np.asarray(self.a_coord, dtype=np.float64)

        motor_groups = (
            (motor.LeakyIntegrateFireMotor, 1, 1.0),
            (
                motor.FitzhughNagumoMotor,
                0,
                self._FN_CROSS_TALK_COEFFICIENT,
            ),
        )
        for motor_type, state_index, coefficient in motor_groups:
            indices = np.asarray(
                [
                    idx
                    for idx, agent in enumerate(self.agents)
                    if isinstance(agent.motor, motor_type)
                ],
                dtype=int,
            )
            if indices.size < 2:
                continue

            group_positions = positions[indices]
            displacement = (
                    group_positions[:, np.newaxis, :]
                    - group_positions[np.newaxis, :, :]
            )
            distance_squared = np.sum(displacement * displacement, axis=2)
            distance_squared = np.maximum(
                distance_squared, self._MIN_DISTANCE_UM ** 2
            )
            inverse_distance = 1.0 / np.sqrt(distance_squared)
            np.fill_diagonal(inverse_distance, 0.0)

            states = np.asarray(
                [self.agents[idx].motor.state[state_index] for idx in indices],
                dtype=np.float64,
            )
            inputs[indices] = coefficient * (inverse_distance @ states)

        return inputs

    def bound(self):
        r = self.env.r
        for i in range(len(self.agents)):
            a_r, a_theta = cart_to_pol(self.a_coord[i])
            a_r_clipped = np.clip(a_r, 0, r)
            self.a_coord[i] = pol_to_cart((a_r_clipped, a_theta))

    def initialize_c(self):
        """
        Initialize the bacteria at (0.9 * r, -3pi/4) of the env. env is a round dish, with r=env
        rad=0 is east.
        :return:
        """
        r = self.env.r
        if not self.config.random:
            return pol_to_cart((0, -np.pi * 3 / 4))
        else:
            rand_r = np.random.uniform(r / 2, r)
            rand_r = rand_r * np.random.choice([-1, 1])
            rand_theta = np.random.uniform(-np.pi, np.pi)
            return pol_to_cart((rand_r, rand_theta))
