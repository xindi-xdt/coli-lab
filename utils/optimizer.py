from collections.abc import Callable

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

def assemble_optimizer(p_cfg, b_cfg, m_cfg, t_cfg):
    if isinstance(b_cfg, configs.BacteriaConfig):
        return Bacteria(p_cfg, b_cfg, m_cfg, t_cfg)
    elif isinstance(b_cfg, configs.GradientDescent):
        return GradientDescent(p_cfg, b_cfg, t_cfg)
    raise NotImplementedError

class Optimizer:
    def __init__(self):
        pass

class AdaptiveIntegrateFire(Optimizer):
    def __init__(self, p_cfg: configs.PopulationConfig, o_cfg: configs.AdaptiveIntegrateFire):
        """
        State: (2, N): V, w
        :param p_cfg:
        :param o_cfg:
        """
        super().__init__()
        self.N = p_cfg.n
        self.state = np.zeros((2, self.N), dtype=np.float64)

    def _initialize(self):
        pass

    def step(self, s):
        pass

    def grad(self, s):

        V = self.state[0]
        w = self.state[1]
        dV = (-V + I_b + k * s - w) / tau_m
        dw = -b * f_target

        return np.array([dV, dw], dtype=np.float64)

    def get_cw(self):


class Bacterium:
    """
    state (1,): K
    a (1,): normalized activity a
    Conventional parameters from Alon (2019): c=1, n=6
    """

    def __init__(self, b_config, m_config, t_config):

        self.m_config = m_config
        self.t_config = t_config

        self.dt = t_config.dt
        self.unit = t_config.unit
        self.i_st = b_config.i_st
        self.c = b_config.c
        self.n = b_config.n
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
        self.motor = build_motor(self.m_config, self.t_config, i0=self.get_i())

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

        self.dt = t_cfg.dt
        self.unit = t_cfg.unit
        self.i_st = b_cfg.i_st
        self.c = b_cfg.c
        self.n = b_cfg.n

        # Placeholder
        self.i = None
        self.state = np.full(self.n_pop, np.nan, dtype=np.float64)

    def _initialize(self, s0: np.ndarray):
        i_st = self.i_st
        n = self.n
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
        c = self.c
        k = self.state.copy()
        i_st = self.i_st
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
        n = self.n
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
    # def __init__(
    #     self,
    #     initial_state,
    #     lr: float,
    #     *,
    #     difference_step: float = 1e-6,
    #     project: Callable[[np.ndarray], np.ndarray] | None = None,
    # ):
    #     self.state = np.asarray(initial_state, dtype=np.float64).copy()
    #     self.lr = float(lr)
    #     self.difference_step = float(difference_step)
    #     self.project = project
    #     self.last_gradient = np.zeros_like(self.state)
    #
    #     if self.state.size == 0 or not np.all(np.isfinite(self.state)):
    #         raise ValueError('initial_state must contain finite values')
    #     if not np.isfinite(self.lr) or self.lr <= 0:
    #         raise ValueError('lr must be positive and finite')
    #     if not np.isfinite(self.difference_step) or self.difference_step <= 0:
    #         raise ValueError('difference_step must be positive and finite')

    # def step(
    #     self,
    #     loss: Callable[[np.ndarray], float] | None = None,
    #     *,
    #     gradient: Callable[[np.ndarray], np.ndarray] | None = None,
    # ) -> np.ndarray:
    #     """Take one step using a loss or its analytical gradient."""
    #     if gradient is None:
    #         if loss is None:
    #             raise ValueError('loss or gradient must be provided')
    #         grad = self.grad(loss)
    #     else:
    #         grad = self._validate_gradient(gradient(self.state.copy()))
    #
    #     updated_state = self.state - self.lr * grad
    #     if self.project is not None:
    #         updated_state = np.asarray(
    #             self.project(updated_state.copy()),
    #             dtype=np.float64,
    #         )
    #         if updated_state.shape != self.state.shape:
    #             raise ValueError(
    #                 'project output must have the same shape as state: '
    #                 f'expected {self.state.shape}, got {updated_state.shape}'
    #             )
    #
    #     if not np.all(np.isfinite(updated_state)):
    #         raise ValueError('updated state must contain finite values')
    #
    #     self.last_gradient = grad.copy()
    #     self.state = updated_state
    #     return self.get_state()
    #
    # def grad(self, loss: Callable[[np.ndarray], float]) -> np.ndarray:
    #     """Estimate the loss gradient using central finite differences."""
    #     gradient = np.zeros_like(self.state)
    #     step = self.difference_step
    #
    #     for index in np.ndindex(self.state.shape):
    #         state_before = self.state.copy()
    #         state_after = self.state.copy()
    #         state_before[index] -= step
    #         state_after[index] += step
    #
    #         value_before = self._loss_value(loss, state_before)
    #         value_after = self._loss_value(loss, state_after)
    #         gradient[index] = (value_after - value_before) / (2 * step)
    #
    #     return gradient
    #
    # def get_state(self) -> np.ndarray:
    #     return self.state.copy()
    #
    # def _validate_gradient(self, gradient) -> np.ndarray:
    #     gradient = np.asarray(gradient, dtype=np.float64)
    #     if gradient.shape != self.state.shape:
    #         raise ValueError(
    #             'gradient output must have the same shape as state: '
    #             f'expected {self.state.shape}, got {gradient.shape}'
    #         )
    #     if not np.all(np.isfinite(gradient)):
    #         raise ValueError('gradient output must contain finite values')
    #     return gradient
    #
    # @staticmethod
    # def _loss_value(
    #     loss: Callable[[np.ndarray], float],
    #     state: np.ndarray,
    # ) -> float:
    #     value = np.asarray(loss(state), dtype=np.float64)
    #     if value.size != 1:
    #         raise ValueError('loss must return one scalar value')
    #
    #     scalar_value = float(value.reshape(-1)[0])
    #     if not np.isfinite(scalar_value):
    #         raise ValueError('loss must return a finite value')
    #     return scalar_value


class Nesterov(GradientDescent):
    def __init__(self, p_cfg, b_cfg, m_cfg, t_cfg):
        super().__init__()
        pass

    def step(self, s):
        pass
    def grad(self, s):
        dk = None
        return dk

