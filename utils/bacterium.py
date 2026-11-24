import numpy as np

if __package__:
    from . import motor
else:
    import sys
    from pathlib import Path

    project_root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(project_root))
    from utils import (
        motor,
    )


def range_normalized(x):
    return np.all((x >= 0) & (x <= 1))


def build_motor(m_config, t_config, i0, N=1):
    if m_config is None:
        print('No motor, bacteria computes S, K, i.')
        return None
    else:
        return motor.assemble_motor(m_config, t_config, i0, N)



# def assemble_bacteria(b_config, m_config, t_config):
#     return Bacteria(b_config, m_config, t_config)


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
        return self.motors.get_cw()