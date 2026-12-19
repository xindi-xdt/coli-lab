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
        print('No motor, bacteria computes S, K, i.')
        return None
    else:
        return motor.assemble_motor(m_config, t_config, i0, N)

def assemble_optimizer(p_cfg, o_cfg, m_cfg, t_cfg):
    if isinstance(o_cfg, configs.BacteriaConfig):
        return Bacteria(p_cfg, o_cfg, m_cfg, t_cfg)
    elif isinstance(o_cfg, configs.GradientDescent):
        return GradientDescent(p_cfg, o_cfg, t_cfg)
    elif isinstance(o_cfg, configs.AdaptiveIntegrateFire):
        return AdaptiveIntegrateFire(p_cfg, o_cfg, t_cfg)
    raise NotImplementedError

class Optimizer:
    def __init__(self):
        pass

    def step(self, s):
        raise NotImplementedError

    def grad(self, s):
        raise NotImplementedError

class AdaptiveIntegrateFire(Optimizer):
    def __init__(self, p_cfg: configs.PopulationConfig, o_cfg: configs.AdaptiveIntegrateFire, t_cfg: configs.TimeConfig):
        """
        State: (2, N): V, w
        :param p_cfg:
        :param o_cfg:
        """
        super().__init__()
        self.o_cfg = o_cfg

        self.N = p_cfg.n
        self.dt = t_cfg.dt / 1000 if t_cfg.unit == 'ms' else t_cfg.dt

        self.state = np.zeros((2, self.N), dtype=np.float64)
        self.spiked = np.zeros(self.N, dtype=bool)

    def _initialize(self):
        self.state[0] = 0
        self.state[1] = 0.3

    def step(self, s):
        b = self.o_cfg.b

        grad = self.grad(s)
        self.state += self.dt * grad

        # Keep the spike visible to the interface after resetting voltage.
        self.spiked = self.state[0] >= self.o_cfg.v_thresh
        self.state[0][self.spiked] = self.o_cfg.v_reset
        self.state[1][self.spiked] += b

    def grad(self, s):
        I_b = self.o_cfg.I_b
        k = self.o_cfg.k
        tau_m = self.o_cfg.tau_v
        b = self.o_cfg.b
        f_target = self.o_cfg.f_target

        V = self.state[0]
        w = self.state[1]
        dV = (-V + I_b + k * s - w) / tau_m
        # dw = np.zeros_like(dV)
        # dw += -b * f_target
        dw = -b * f_target * w

        return np.array([dV, dw], dtype=np.float64)

    def get_cw(self):
        return self.spiked.copy()


class Bacterium:
    """
    state (1,): K
    a (1,): normalized activity a
    Conventional parameters from Alon (2019): c=1, n=6
    """

    def __init__(self, b_cfg, m_cfg, t_cfg):

        self.m_cfg = m_cfg
        self.t_cfg = t_cfg
        self.b_cfg = b_cfg

        self.dt = t_cfg.dt
        self.unit = t_cfg.unit

        self.i_st = b_cfg.i_st
        self.c = b_cfg.c
        self.n = b_cfg.n
        # self.s0 = b_config.s0

        # Placeholder
        self.i = None
        self.state = np.array([np.nan, ], dtype=np.float64)


    def _initialize(self, s0: float):
        """
        Initialize K to steady state.
        :param s0: Initial stimulant s.
        :return:
        """
        i_st = self.i_st
        n = self.n
        if not range_normalized(s0) or not range_normalized(i_st):
            raise ValueError('s0 and i_st must lie in [0, 1]')

        self.state = s0 * (i_st / (1 - i_st)) ** (1 / n)

        self.update_i(s0)  # Must go after self.state[0]
        self.motor = build_motor(self.m_cfg, self.t_cfg, i0=self.get_i())

        return None

    def step(self, s, fetch=None):
        """Advance the bacterium and its motor by one timestep.

        ``i_syn`` is an optional input from neighbouring motors. It is added
        to the bacterium's own receptor activity for LIF and FitzHugh-Nagumo
        motors. Other motor types retain their original input.
        """
        grad = self.grad(s)
        self.state += self.dt * grad
        # TODO: secondary, implement fetch

        if isinstance(self.motor, motor.Motor):
            i = self.get_i()
            self.motor.step(i)

        return None

    def grad(self, s):
        c = self.c
        k = self.state.copy()
        i_st = self.i_st
        i = self.i
        # Update dk
        dk = c * k * (i_st - i)
        # Update a
        self.update_i(s)

        return dk

    def get_k(self) -> float:
        return self.state[0].copy()

    def get_i(self) -> float:
        return self.i[0].copy()

    def get_m(self) -> float | None:
        if isinstance(self.motor, motor.Motor):
            return self.motor.get_v()
        else:
            return None

    def update_i(self, s) -> None:
        k = self.state.copy()
        n = self.n
        self.i = (1 + (s / k) ** n) ** (-1)
        return None

    def get_cw(self):
        if isinstance(self.motor, motor.Motor):
            return self.motor.get_cw()
        else:
            raise NotImplementedError('Motor is None')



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
        # self.i_st = b_cfg.i_st
        # self.c = b_cfg.c
        # self.n = b_cfg.n

        # Placeholder
        self.i = None
        self.state = np.full(self.n_pop, np.nan, dtype=np.float64)

    def _initialize(self, s0: np.ndarray):
        i_st = self.b_cfg.i_st
        n = self.b_cfg.n
        if not range_normalized(s0) or not range_normalized(i_st):
            raise ValueError('s0 and a_st must lie in [0, 1]')
        if not s0.shape==self.state.shape:
            raise ValueError('s0 and a_st must have the same shape')

        self.state[:] = s0 * (i_st / (1 - i_st)) ** (1 / n)
        self.update_i(s0)  # Must go after self.state[:]
        self.motors = build_motor(self.m_cfg, self.t_cfg, self.get_i(), self.n_pop)

        return None


    def step(self, s, fetch=None):
        grad = self.grad(s)
        self.state += self.dt * grad
        # TODO: secondary, implement fetch

        i = self.get_i()
        # TODO: cross-talk
        # if isinstance(
        #         self.motor,
        #         (motor.LeakyIntegrateFireMotor, motor.FitzhughNagumoMotor),
        # ):
        #     i += i_syn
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


class Nesterov(GradientDescent):
    def __init__(self, p_cfg, b_cfg, m_cfg, t_cfg):
        super().__init__()
        pass

    def step(self, s):
        pass
    def grad(self, s):
        dk = None
        return dk

