import numpy as np

if __package__:
    from . import motor, configs
else:
    import sys
    from pathlib import Path

    project_root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(project_root))
    from utils import (
        motor,
        configs
    )


def range_normalized(x):
    return np.all((x >= 0) & (x <= 1))


def build_motor(m_config, t_config, i0, N=1):
    if m_config is None:
        return None
    else:
        return motor.assemble_motor(m_config, t_config, i0, N)


def assemble_optimizer(o_cfg, t_cfg, p_cfg=None, m_cfg=None):
    """Construct the optimizer selected by the configuration type."""
    if isinstance(o_cfg, configs.BacteriaConfig):
        return Bacteria(p_cfg, o_cfg, m_cfg, t_cfg)
    elif isinstance(o_cfg, configs.GradientDescent):
        return GradientDescent(p_cfg, o_cfg, t_cfg)
    elif isinstance(o_cfg, configs.AIF1):
        return AIF1(o_cfg, t_cfg)
    elif isinstance(o_cfg, configs.AIF2):
        return AIF2(o_cfg, t_cfg)
    elif isinstance(o_cfg, configs.AIF3):
        return AIF3(o_cfg, t_cfg)
    raise NotImplementedError


class Optimizer:
    def __init__(self, o_cfg, t_cfg: configs.TimeConfig):
        self.o_cfg = o_cfg
        self.dt = t_cfg.dt
        self.unit = t_cfg.unit

    def step(self, s):
        raise NotImplementedError

    def grad(self, s):
        raise NotImplementedError

class AIF(Optimizer):
    def __init__(self, o_cfg: configs.OptimizerConfig, t_cfg: configs.TimeConfig):
        super().__init__(o_cfg, t_cfg)
        N = self.o_cfg.N

        # Placeholder
        self.i = None
        self.state = np.full((3, N), np.nan, dtype=np.float64)

    def _adapted_k(self, s0):
        """Invert the Hill response at the target activity."""
        i_st = self.o_cfg.i_st
        return s0 * (i_st / (1 - i_st)) ** (1 / self.o_cfg.m)

    def _initialize(self, s0: np.ndarray):
        """Adapt to each starting concentration before initializing the motor."""
        if not np.all(np.isfinite(s0) & (s0 > 0)) or not 0 < self.o_cfg.i_st < 1:
            raise ValueError('Initial S must be positive and finite, and 0 < i_st < 1.')
        if s0.shape != self.state[0].shape:
            raise ValueError('Expected one initial concentration per agent.')

        self.state[0] = self._adapted_k(s0)
        self.update_i(s0)
        self.state[1] = self.o_cfg.k1 * self.i + self.o_cfg.v_eqm
        self.state[2] = 0

    def step(self, s):
        # Match the LIF motor: detect once, reset, then integrate from reset.
        spiked = self.state[1] >= self.o_cfg.v_th
        self.state[1, spiked] = self.o_cfg.v_reset
        self.state += self.dt * self.grad(s, spiked)

    def grad(self, s, spiked=None):
        # Adaptation and motor voltage use the same activity at the current K.
        self.update_i(s)
        dK = self.get_dk()

        # Update dV
        k1 = self.o_cfg.k1
        k2 = self.o_cfg.k2
        v_eqm = self.o_cfg.v_eqm
        V = self.state[1]
        dV = -(V - v_eqm) + self.i * k1

        # Update dVs
        Vs = self.state[2]
        if spiked is None:
            spiked = V >= self.o_cfg.v_th
        dVs = -k2 * Vs + spiked / self.dt
        return np.array([dK, dV, dVs])

    def get_k(self) -> np.ndarray:
        return self.state[0].copy()

    def get_i(self) -> np.ndarray:
        return self.i.copy()

    def get_v(self) -> np.ndarray:
        return self.state[1].copy()

    def get_vs(self) -> np.ndarray:
        return self.state[2].copy()

    def get_cw(self):
        return self.state[2] > self.o_cfg.vs_th

    def get_dk(self):
        raise NotImplementedError

    def update_i(self, s):
        raise NotImplementedError

class AIF1(AIF):
    """
    ---AGENT DO NOT REMOVE---
    This is equivalent of bacteria Barkai-Leibler model + LIF motor
    Logarithmic sensitivity dK/dt=cK(ist-i), nonlinear i
    State: (3, N): K, V, Vs
    ---AGENT DO NOT REMOVE---
    """

    def __init__(self, o_cfg: configs.OptimizerConfig, t_cfg: configs.TimeConfig):
        super().__init__(o_cfg, t_cfg)

    def get_dk(self):
        c = self.o_cfg.c
        K = self.state[0]
        i_st = self.o_cfg.i_st
        # Update dK
        return c * K * (i_st - self.i)

    def update_i(self, s):
        k = self.state[0].copy()
        m = self.o_cfg.m
        self.i = (1 + (s / k) ** m) ** (-1)
        return None


class AIF2(AIF):
    """
    ---AGENT DO NOT REMOVE---
    Linear dK/dt, nonlinear i
    State: (3, N): K, V, Vs
    ---AGENT DO NOT REMOVE---
    """

    def __init__(self, o_cfg: configs.AIF2, t_cfg: configs.TimeConfig):
        super().__init__(o_cfg, t_cfg)

    def get_dk(self):
        c = self.o_cfg.c
        i_st = self.o_cfg.i_st
        return c * (i_st - self.i)

    def update_i(self, s):
        k = self.state[0].copy()
        m = self.o_cfg.m
        self.i = (1 + (s / k) ** m) ** (-1)
        return None


class AIF3(AIF):
    """
    ---AGENT DO NOT REMOVE---
    Linear i, linear dK/dt.
    State: (3, N): K, V, Vs
    ---AGENT DO NOT REMOVE---
    """

    def __init__(self, o_cfg: configs.AIF3, t_cfg: configs.TimeConfig):
        super().__init__(o_cfg, t_cfg)

    def _adapted_k(self, s0):
        return s0 + self.o_cfg.i_st

    def update_i(self, s):
        self.i = self.state[0] - s

    def get_dk(self):
        c = self.o_cfg.c
        i_st = self.o_cfg.i_st
        return c * (i_st - self.i)


class Bacteria:
    """
    state (n,): K
    a (n,): normalized activity a
    """

    def __init__(self, p_cfg, b_cfg, m_cfg, t_cfg):
        """
        Conventional parameters from Alon (2019): c=1, n=6
        :param p_cfg: population
        :param b_cfg:
        :param m_cfg:
        :param t_cfg:
        """
        self.n_pop = p_cfg.n
        self.m_cfg = m_cfg
        self.t_cfg = t_cfg
        self.b_cfg = b_cfg

        self.dt = t_cfg.dt
        self.unit = t_cfg.unit

        # Placeholder
        self.i = None
        self.state = np.full(self.n_pop, np.nan, dtype=np.float64)

    def _initialize(self, s0: np.ndarray):
        i_st = self.b_cfg.i_st
        n = self.b_cfg.n
        # The Hill response depends on S/K, so S can exceed one in a step experiment.
        if not np.all(np.isfinite(s0) & (s0 > 0)) or not 0 < i_st < 1:
            raise ValueError('Initial S must be positive and finite, and 0 < i_st < 1.')
        if s0.shape != self.state.shape:
            raise ValueError('Expected one initial concentration per agent.')

        self.state[:] = s0 * (i_st / (1 - i_st)) ** (1 / n)
        self.update_i(s0)  # Must go after self.state[:]
        self.motors = build_motor(self.m_cfg, self.t_cfg, self.get_i(), self.n_pop)

        return None

    def step(self, s, fetch=None):
        grad = self.grad(s)
        self.state += self.dt * grad
        i = self.get_i()
        if isinstance(self.motors, motor.Motor):
            self.motors.step(i)

        return None

    def grad(self, s):
        c = self.b_cfg.c
        k = self.state.copy()
        i_st = self.b_cfg.i_st
        i = self.i
        # Update dK
        dk = c * k * (i_st - i)
        # Update a
        self.update_i(s)

        return dk

    def get_k(self) -> np.ndarray:
        return self.state.copy()

    def get_i(self) -> np.ndarray:
        return self.i.copy()

    def get_m(self) -> np.ndarray:
        return self.motors.get_v()

    def update_i(self, s):
        k = self.state.copy()
        n = self.b_cfg.n
        self.i = (1 + (s / k) ** n) ** (-1)
        return None

    def get_cw(self):
        if self.motors is not None:
            return self.motors.get_cw()
        return None


class LinearK(Bacteria):
    """Integrate the activity error in K directly, using the same timing as Bacteria."""

    def grad(self, s):
        dk = self.b_cfg.c * (self.b_cfg.i_st - self.i)
        self.update_i(s)
        return dk


class GradientDescent:
    """Minimize a scalar loss with gradient descent.

    The loss may represent repellent concentration directly. To seek an
    attractant maximum, minimize the negative concentration instead.
    """

    def __init__(self, p_cfg, b_cfg, t_cfg):
        self.n = p_cfg.n
        self.lr = b_cfg.lr
        self.dt = t_cfg.dt
        self.difference_step = b_cfg.d_step

    def step(self, grad):
        d_xy = grad * self.lr * self.dt

        return d_xy
