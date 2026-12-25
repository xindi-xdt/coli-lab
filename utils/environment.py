from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from utils.configs import DotAndSlab
from utils.helper import cart_to_pol, pol_to_cart

if __package__:
    from . import configs, graphics
else:
    import sys

    project_root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(project_root))
    from utils import (
        configs,
        graphics,
    )


def sigmoid(rho, k, r_attr, r):
    return 1 / (1 + np.exp(k * (rho - r_attr * r)))


def build_env(config: configs.EnvironmentConfig):
    if isinstance(config, configs.Sigmoid):
        env = Sigmoid(config)
    elif isinstance(config, configs.Hotpot):
        env = Hotpot(config)
    elif isinstance(config, configs.Linear):
        env = Linear(config)
    elif isinstance(config, configs.Axial):
        env = Axial(config)
    elif isinstance(config, configs.SpikeAndSlab):
        env = SpikeAndSlab(config)
    elif isinstance(config, configs.Gaussian):
        env = Gaussian(config)
    elif isinstance(config, configs.Quadratic):
        env = Quadratic(config)
    elif isinstance(config, configs.Saddle):
        env = Saddle(config)
    elif isinstance(config, configs.DotAndSlab):
        env = DotAndSlab(config)
    else:
        raise ValueError(f"Unsupported environment config: {type(config).__name__}")
    return env


def get_rho(xy: np.ndarray):
    x = xy[0]
    y = xy[1]
    rho = np.hypot(x, y)
    return rho


class Environment:
    S_BASE = 1e-10  # In quadratic, s(0.001)=1e-10

    def __init__(self):
        """
        A petri dish environment. Contains s, an attractant for bacteria.
        r: radius (um)
        :param config:
        """
        self.name = ''

    def get_s(self, *args, **kwargs):
        """Return concentration bounded by the shared base and ``s_max``."""
        raise NotImplementedError
        s = self._get_s(xy)
        return np.clip(s, self.S_BASE, self.s_max)

    def _get_s(self, *args, **kwargs):
        """Calculate the environment-specific, unpadded concentration."""
        raise NotImplementedError

    def get_grad(self, xy: np.ndarray):
        raise NotImplementedError


class OneDimension(Environment):
    """Runs S = [S_BASE, 1]"""

    def __init__(self):
        super().__init__()
        self.x = 100
        self.s_max = 1

    def get_s(self, x: np.ndarray):
        s = self._get_s(x)
        return np.clip(s, self.S_BASE, self.s_max)


class Slope(OneDimension):
    """ / """

    def __init__(self, s0=0.0):
        super().__init__()
        self.name = 'Slope'
        self.s0 = s0

    def _get_s(self, x: np.ndarray):
        frac_x = x / self.x


        return self.s0 + frac_x * (1 - self.s0)

class Exponential(OneDimension):

    def __init__(self, s0=0.0):
        super().__init__()
        self.name = 'Exponential'
        self.s0 = s0


    def _get_s(self, x: np.ndarray):
        frac_x = x / self.x
        return self.s0 * 2 ** (frac_x)

class Slab(OneDimension):
    """ -- """

    def __init__(self, ):
        super().__init__()
        self.name = 'Slab'

    def _get_s(self, x: np.ndarray):
        return np.full_like(x, 0.5, dtype=float)


class SlopeSlab(OneDimension):
    """ _/ """

    def __init__(self, ):
        super().__init__()
        self.name = 'Slopeslab'

    def _get_s(self, x: np.ndarray):
        return np.maximum(x / self.x, 0.5)


class Jump(OneDimension):
    """ _- """

    def __init__(self, ):
        super().__init__()
        self.name = 'Jump'

    def _get_s(self, x: np.ndarray):
        return np.where(x / self.x > 0.75, 1.0, 0.5)


class Dot(OneDimension):
    """ _--_ """

    def __init__(self, ):
        super().__init__()
        self.name = 'Dot'

    def _get_s(self, x: np.ndarray):
        """Triangular peak centered at 50% of the domain, zero outside 40–60%."""
        frac_x = x / self.x
        return np.where((frac_x >= 0.45) & (frac_x <= 0.55), 1.0, 0)


class SpikeSlab(OneDimension):
    r""" _/\_ """

    def __init__(self, ):
        super().__init__()
        self.name = 'SpikeSlab'

    def _get_s(self, x: np.ndarray):
        frac_x = x / self.x
        return np.interp(frac_x, [0.3, 0.5, 0.7], [0.0, 1, 0.0])


class TwoDimension(Environment):
    def __init__(self, config):
        super().__init__()
        self.s_max = config.s_max
        if self.s_max < self.S_BASE:
            raise ValueError(
                f's_max must be at least the S base of {self.S_BASE}, '
                f'got {self.s_max}'
            )
        self.r = config.r_um

    def get_s(self, xy: np.ndarray):
        """Return concentration bounded by the shared base and ``s_max``."""
        # raise NotImplementedError
        s = self._get_s(xy)
        return np.clip(s, self.S_BASE, self.s_max)


class Circle(TwoDimension):
    def __init__(self, config):
        super().__init__(config)

    def _validate_rho(self, rho: np.ndarray):
        # rho = np.asarray(rho, dtype=float)
        frac_r = rho / self.r
        tolerance = 10 * np.finfo(float).eps
        if np.any(frac_r > 1 + tolerance) or np.any(frac_r < -tolerance):
            raise ValueError(f'frac_r has elements not in [0, 1], check Interface bound()')
        return None


######***######

class Linear(Circle):
    def __init__(self, config):
        super().__init__(config)
        self.name = 'Linear'

    def _get_s(self, xy: np.ndarray):
        rho = get_rho(xy)
        frac_r = rho / self.r
        return (1.0 - frac_r) * self.s_max

    def get_grad(self, xy: np.ndarray):
        rho, theta = cart_to_pol(xy)
        grad_r = np.ones_like(rho) * (-1) * self.s_max / self.r
        grad_r[rho == 0] = 0
        dx, dy = pol_to_cart(np.array([grad_r, theta]))

        return np.array([dx, dy])


class Axial(Circle):
    """Linear or quadratic field along x, with no dependence on y."""

    def __init__(self, config: configs.Axial):
        super().__init__(config)
        self.name = 'Axial'
        self.offset = config.offset
        self.slope = config.slope
        self.curvature = config.curvature

    def _get_s(self, xy: np.ndarray):
        x = np.asarray(xy[0], dtype=float)
        return self.offset + self.slope * x - 0.5 * self.curvature * x ** 2

    def get_grad(self, xy: np.ndarray):
        # Use zero on the plateaus, including the clipping thresholds.
        xy = np.asarray(xy, dtype=float)
        s = self._get_s(xy)
        interior = (self.S_BASE < s) & (s < self.s_max)
        grad = np.zeros_like(xy)
        grad[0] = np.where(interior, self.slope - self.curvature * xy[0], 0.0)
        return grad


class SpikeAndSlab(Circle):
    """Disjoint, continuously differentiable peaks on a flat background."""

    def __init__(self, config: configs.SpikeAndSlab):
        super().__init__(config)
        self.name = 'Spike and slab'
        self.base = config.base
        self.peaks = (
            (config.local_x, config.local_radius, config.local_height),
            (config.global_x, config.global_radius, self.s_max),
        )
        if not self.S_BASE <= self.base < config.local_height < self.s_max:
            raise ValueError('Require S_BASE <= base < local_height < s_max.')
        for centre, radius, _ in self.peaks:
            if radius <= 0 or abs(centre) + radius > self.r:
                raise ValueError('Each peak must have positive radius and fit in the disk.')
        if abs(config.global_x - config.local_x) < config.local_radius + config.global_radius:
            raise ValueError('The two peaks must not overlap.')

    @staticmethod
    def _profile(dx, y, radius):
        return np.maximum(1.0 - (dx ** 2 + y ** 2) / radius ** 2, 0.0)

    def _get_s(self, xy: np.ndarray):
        x, y = np.asarray(xy, dtype=float)
        s = np.full_like(x, self.base)
        for centre, radius, height in self.peaks:
            s += (height - self.base) * self._profile(x - centre, y, radius) ** 2
        return s

    def get_grad(self, xy: np.ndarray):
        xy = np.asarray(xy, dtype=float)
        x, y = xy
        grad = np.zeros_like(xy)
        for centre, radius, height in self.peaks:
            dx = x - centre
            scale = -4.0 * (height - self.base) / radius ** 2
            factor = scale * self._profile(dx, y, radius)
            grad[0] += factor * dx
            grad[1] += factor * y
        return grad


class DotAndSlab(Circle):
    def __init__(self, config: configs.DotAndSlab):
        super().__init__(config)
        self.name = 'Dot and slab'

    def _get_s(self, xy: np.ndarray):
        rho = get_rho(xy)

        frac_r = rho / self.r

        return (frac_r <= 0.1).astype(float)


class Gaussian(Circle):
    """A radial Gaussian whose standard deviation is ``k * radius``."""

    def __init__(self, config: configs.Gaussian):
        super().__init__(config)
        self.name = 'Gaussian'
        self.w = config.width
        if self.w <= 0:
            raise ValueError(f'Gaussian width must be positive, got {self.w}')

    def _get_s(self, xy: np.ndarray):
        # self.s_max * np.exp(-0.5 / (self.k ** 2) * (rho / self.r) ** 2)
        # rho = get_rho(xy)
        x = xy[0]
        y = xy[1]
        # r_tilde = rho
        num = x ** 2 + y ** 2
        denom = 2 * (self.r * self.w) ** 2

        return self.s_max * np.exp(-num / denom)

    def get_grad(self, xy: np.ndarray):
        s = self._get_s(xy)  # TODO: no clipping
        sigma = self.w * self.r

        grad = -s / sigma ** 2 * xy
        return grad


class Sigmoid(Circle):
    def __init__(self, config: configs.Sigmoid):
        super().__init__(config)
        self.name = 'Sigmoid'
        self.k = config.k
        self.r_attr = config.k_attractant

    def _get_s(self, xy: np.ndarray):
        rho = get_rho(xy)

        return sigmoid(rho, self.k, self.r_attr, self.r)
        return self.sigmoid(rho)

    # def sigmoid(self, rho):
    #     return 1 / (1 + np.exp(self.k * (rho - self.r_attr * self.r)))

    def change_s(self, c, action):
        pass

    def get_grad(self, xy: np.ndarray):
        rho, theta = cart_to_pol(xy)
        sgm = sigmoid(rho, self.k, self.r_attr, self.r)
        grad_r = sgm * (sgm - 1) * self.k
        dx, dy = pol_to_cart(np.array([grad_r, theta]))
        return np.array([dx, dy])

        # rho = get_rho(xy)
        # sg = sigmoid(rho, self.k, self.r_attr, self.r)
        # grad = sg * (1 - sg)
        # return grad


class Quadratic(Circle):
    """A vertical quadratic with zero concentration around the center."""

    def __init__(self, config: configs.Quadratic):
        super().__init__(config)
        self.name = 'Quadratic'

    def _get_s(self, xy: np.ndarray):
        x = xy[1]

        s_norm = (x / self.r) ** 2
        return self.s_max * np.clip(s_norm, self.S_BASE, 1.0)

    def get_grad(self, xy: np.ndarray):
        xy = np.asarray(xy, dtype=float)
        y = xy[1]

        raw_s = self.s_max * (y / self.r) ** 2

        grad = np.zeros_like(xy, dtype=float)
        grad[1] = 2.0 * self.s_max * y / self.r ** 2

        return grad


class Saddle(Circle):
    """A bounded hyperbolic paraboloid centered at concentration 0.5."""

    def __init__(self, config: configs.Saddle):
        super().__init__(config)
        self.name = 'Saddle'
        # self.k = config.k
        # if not 0 < self.k <= 1:
        #     raise ValueError(f'Saddle k must be in (0, 1], got {self.k}')

    def _get_s(self, xy: np.ndarray):
        x = xy[0]
        y = xy[1]
        r = self.r

        s_norm = 0.5 + 0.5 * (y / r) ** 2 - 0.5 * (x / r) ** 2

        return self.s_max * np.clip(s_norm, self.S_BASE, 1.0)

    def get_grad(self, xy: np.ndarray):
        xy = np.asarray(xy, dtype=float)
        x, y = xy

        # Use self.r here to match the current _get_s().
        scale = self.r
        raw_s = self.s_max * (
                0.5 + (y ** 2 - x ** 2) / (2.0 * scale ** 2)
        )
        grad = self.s_max * np.array([-x, y]) / scale ** 2


class Hotpot(Circle):
    def __init__(self, config: configs.Hotpot):
        super().__init__(config)
        self.name = 'Hotpot'
        self.k = config.k
        self.r_attr = config.k_attractant

    def sigmoid(self, rho):
        return 1 / (1 + np.exp(self.k * (rho - self.r_attr * self.r)))

    def _get_s(self, xy: np.ndarray):
        rho = get_rho(xy)
        r_norm = rho / self.r
        s = sigmoid(rho, self.k, self.r_attr, self.r)
        s += (-r_norm ** 4 + r_norm ** 2)
        return s

    def get_grad(self, xy: np.ndarray):
        rho = get_rho(xy)
        r_norm = rho / self.r
        sgm = sigmoid(rho, self.k, self.r_attr, self.r)

        # TODO: codex, double check
        grad_r = (
                -self.k * sgm * (1.0 - sgm)
                + (2.0 * r_norm - 4.0 * r_norm ** 3) / self.r
        )
        radial_unit = np.divide(
            xy, rho, out=np.zeros_like(xy, dtype=float), where=rho > 0
        )
        # raw_s = sgm - r_norm ** 4 + r_norm ** 2
        # grad = (
        #         -self.k * sgm * (1.0 - sgm)
        #         + (2.0 * r_norm - 4.0 * r_norm ** 3) / self.r
        # return grad  # TODO: this version is wrong only bottom-left quadrant

        return grad_r * radial_unit


def main():
    sig_cfg = configs.Sigmoid(r_um=100, s_max=1, k=1, k_attractant=0.3)
    lin_cfg = configs.Linear(r_um=100, s_max=1)
    gs_cfg = configs.Gaussian(r_um=100, s_max=1, width=0.3)
    quad_cfg = configs.Quadratic(r_um=100, s_max=1)
    sad_cfg = configs.Saddle(r_um=100, s_max=1, k=0.5)
    hot_cfg = configs.Hotpot(r_um=100, s_max=1, k=1, k_attractant=0.3)
    dot_slab_cfg = configs.DotAndSlab(r_um=50, s_max=1)

    cfgs = [lin_cfg, sig_cfg, gs_cfg, quad_cfg, sad_cfg, hot_cfg]
    cfgs = [dot_slab_cfg]
    for cfg in cfgs:
        env = build_env(cfg)
        fig, ax = plt.subplots(1, 1)
        graphics.plot_2d_env(env, ax)
        plt.show()


if __name__ == "__main__":
    main()
