import numpy as np
from scipy.optimize import brentq

if __package__:
    from . import configs
else:
    import sys
    from pathlib import Path

    project_root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(project_root))
    from utils import (
        configs,
    )


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def assemble_motor(motor_config, time_config, i0, N=1):
    """
    Calls specific motor based on motor_config.motor_type

    :return: motor
    """
    # m_type = motor_config.motor_type
    if isinstance(motor_config, configs.FitzhughNagumo):
        return FitzhughNagumoMotor(motor_config, time_config, i0, N)
    elif isinstance(motor_config, configs.LeakyIntegrateFire):
        return LeakyIntegrateFireMotor(motor_config, time_config, i0, N)
    elif isinstance(motor_config, configs.FixedLIF):
        return FixedLIFMotor(motor_config, time_config)
    else:
        raise NotImplementedError


class Motor:
    def __init__(self, motor_config, time_config):
        """
        Initialization: the motor is running by default.
        :param motor_config:
        :param time_config:
        """
        self.config = motor_config
        self.dt = time_config.dt
        self.unit = time_config.unit
        # self.cw = False

        self.state = None

    def step(self, i, fetch=None):
        raise NotImplementedError

    def grad(self, i, fetch):
        raise NotImplementedError

    def get_v(self):
        return self.state[0].copy()

    def get_cw(self):
        raise NotImplementedError


class FixedLIFMotor(Motor):
    """
    Equilibrium: 0
    Threshold > 0
    """

    def __init__(self, motor_config, time_config):
        super().__init__(motor_config, time_config)
        v0 = self.config.reset
        self.state = np.array([v0, ], dtype=np.float64)
        self.fire = (self.state[0] >= self.config.threshold)
        self.fire_elapsed = 0.0

    def step(self, i, fetch=None):
        threshold = self.config.threshold
        reset = self.config.reset
        dur_fire = self.config.dur_fire

        if self.fire:
            dt_seconds = self.dt / 1000 if self.unit == 'ms' else self.dt
            self.fire_elapsed += dt_seconds
            if self.fire_elapsed >= dur_fire:
                self.state[0] = reset
                self.fire = False
                self.fire_elapsed = 0.0
            return {}

        grad, items = self.grad(i, fetch)
        self.state = self.state + grad * self.dt
        if self.state[0] >= threshold:
            self.state[0] = threshold
            self.fire = True

        return items

    def grad(self, i, fetch):
        k = self.config.k
        v = self.state[0]
        dv = -v + i * k
        items = {}
        return np.array([dv]), items

    def get_cw(self):
        return self.fire


class LeakyIntegrateFireMotor(Motor):
    """
    Spike is a dirac function. Remove fat spike.
    State: (v_m, v_s): membrane voltage, synaptic voltage
    """

    def __init__(self, motor_config: configs.LeakyIntegrateFire, time_config: configs.TimeConfig, i0: float, N: int):
        super().__init__(motor_config, time_config)
        self.N = N
        self.state = np.zeros((2, N), dtype=np.float64)
        self._initialize(i0)

    def _initialize(self, i0):
        """
        Initialize to steady state.
        :return:
        """
        k1 = self.config.k1
        v_eqm = self.config.v_eqm
        self.state[0] = k1 * i0 + v_eqm

    def step(self, i_m, fetch=None):
        """
        Takes a step, calculates gradient.
        If fire:
            vm to reset. Pass this information to vs.
            vs always listens to vm, it is a low pass filter for that.
        :param i_m:
        :param fetch:
        :return:
        """
        reset = self.config.reset
        above_th = (self.state[0] >= self.config.v_threshold)
        i_s = np.zeros(self.N, dtype=bool)
        i_s[above_th] = True
        self.state[0][above_th] = reset

        # if above_th:
        #     # Emit a spike, reset.
        #     i_s = 1
        #
        #     self.state[0] = reset
        # else:
        #     i_s = 0
        i = np.array([i_m, i_s])
        grad, items = self.grad(i, fetch)
        self.state = self.state + grad * self.dt

        return items

    def grad(self, i: np.ndarray, fetch):
        """ i has the same shape as self.state!"""

        k1 = self.config.k1
        k2 = self.config.k2
        v_eqm = self.config.v_eqm

        v = self.state[0]
        dv = -(v - v_eqm) + i[0] * k1

        v_s = self.state[1]
        dv_s = -k2 * v_s + i[1] / self.dt
        items = {}
        return np.array([dv, dv_s]), items

    def get_cw(self):
        return self.state[1] > self.config.vs_threshold

    def get_vs(self):
        return self.state[1].copy()


class AdaptiveIntegrateFire(Motor):
    def __init__(self, motor_config, time_config):
        super().__init__(motor_config, time_config)
        pass

    def step(self, i, fetch=None):
        pass

    def grad(self, i, fetch):
        pass


class FitzhughNagumoMotor(Motor):
    """
    States (2,): v, w
    TODO: to perturb v0, w0, make sure it doesn't lead to outta range problems.
    """

    def __init__(self, motor_config, time_config, i0, N):
        super().__init__(motor_config, time_config)
        self.config = motor_config
        self.state = np.zeros((2, N), dtype=np.float64)
        self._initialize(i0)

    def _initialize(self, i0):
        """Initialize at the lowest-voltage stable equilibrium."""
        if isinstance(i0, float):
            i0 = np.array([i0])
        N = self.state.shape[1]
        for i in range(N):
            if self.config.perturb:
                raise NotImplementedError('Perturbation is not implemented yet, invalid')
                # self.state = np.random.normal(loc=0, scale=1, size=2)  # w range should be smaller?

            equilibria = self._find_equilibria(i0[i])
            stable_equilibria = [
                v for v in equilibria if self._is_stable_equilibrium(v)
            ]

            # An oscillatory regime can have no stable equilibrium. It still starts at
            # an equilibrium so there is no artificial transient from initialization.
            candidates = stable_equilibria or equilibria
            v = min(candidates)
            w = self.config.m * sigmoid(self.config.k * v) + self.config.w0
            self.state[0, i] = v
            self.state[1, i] = w
        return None

    def _find_equilibria(self, i):
        """Find all intersections of the v and w nullclines."""
        m = self.config.m
        k = self.config.k
        w0 = self.config.w0

        def residual(v):
            w_from_dv = -v ** 3 + v + i
            w_from_dw = m * sigmoid(k * v) + w0
            return w_from_dv - w_from_dw

        # At these bounds the cubic term is larger than every other term, so
        # every equilibrium lies inside the search interval.
        v_limit = 2 + abs(i) + abs(m) + abs(w0)
        v_grid = np.linspace(-v_limit, v_limit, 1_000)
        residuals = residual(v_grid)
        crossings = np.flatnonzero(
            np.signbit(residuals[:-1]) != np.signbit(residuals[1:])
        )
        roots = [
            brentq(residual, v_grid[idx], v_grid[idx + 1])
            for idx in crossings
        ]

        if not roots:
            raise RuntimeError('Could not find a FitzHugh-Nagumo equilibrium.')

        return roots

    def _is_stable_equilibrium(self, v):
        """Return whether the continuous system is locally stable at v."""
        m = self.config.m
        k = self.config.k
        tau_v = self.config.tau_v
        tau_w = self.config.tau_w
        sigmoid_v = sigmoid(k * v)

        jacobian = np.array([
            [(1 - 3 * v ** 2) / tau_v, -1 / tau_v],
            [m * k * sigmoid_v * (1 - sigmoid_v) / tau_w, -1 / tau_w],
        ])
        eigenvalues = np.linalg.eigvals(jacobian)
        return np.all(eigenvalues.real < 0)

    def step(self, i, fetch=None):
        grad, items = self.grad(i, fetch)
        self.state = self.state + grad * self.dt
        return items

    def grad(self, i, fetch):
        v = self.state[0]
        w = self.state[1]

        # epsilon = self.config.epsilon
        m = self.config.m
        k = self.config.k
        w0 = self.config.w0
        tau_v = self.config.tau_v
        tau_w = self.config.tau_w

        dv = (-v ** 3 + v - w + i) / tau_v  # TODO: 0.2 or 0.02 can work
        dw = (m * sigmoid(k * v) - w + w0) / tau_w

        d_soma = np.array([dv, dw])
        items = {}
        if fetch is not None:
            for f in fetch:
                if f == 'w':
                    items['w'] = w.copy()
        return d_soma, items

    def get_cw(self):
        return self.state[0] > 0
