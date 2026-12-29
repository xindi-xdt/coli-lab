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
    """Physical fields declare their minimum over the entire accessible domain."""

    s_min = 0.0
    S_BASE = 1e-10  # Numerical floor applied when an agent senses the field.

    def __init__(self):
        """
        A petri dish environment. Contains s, an attractant for bacteria.
        r: radius (um)
        :param config:
        """
        self.name = ''

    def get_s(self, *args, **kwargs):
        """Return physical concentration before measurement noise or sensor clipping."""
        raise NotImplementedError

    def _get_s(self, *args, **kwargs):
        """Calculate the environment-specific, unpadded concentration."""
        raise NotImplementedError

    def get_grad(self, xy: np.ndarray):
        raise NotImplementedError


class OneDimension(Environment):
    """Physical concentration on the interval [0, r_um]."""

    s_max = 1.0

    def __init__(self, *, r_um=100):
        super().__init__()
        if not np.isfinite(r_um) or r_um <= 0:
            raise ValueError("r_um must be finite and positive.")
        self.r_um = r_um

    @property
    def midpoint(self):
        return self.r_um / 2

    def get_s(self, x: np.ndarray):
        s = self._get_s(np.asarray(x, dtype=float))
        return np.clip(s, self.s_min, self.s_max)


class Slope(OneDimension):
    """Linear field S(x) = s0 + gradient * x."""

    def __init__(self, s0=0.0, *, r_um=100, gradient=None, s_max=None):
        super().__init__(r_um=r_um)
        if gradient is not None and s_max is not None:
            raise ValueError("Specify either gradient or the legacy endpoint s_max.")
        self.name = 'Slope'
        self.s0 = s0
        if gradient is None:
            self.s1 = 1.0 if s_max is None else s_max
        else:
            self.s1 = s0 + gradient * r_um
        if not np.isfinite([self.s0, self.s1]).all() or self.s_min < 0:
            raise ValueError("Both endpoint concentrations must be finite and nonnegative.")

    @classmethod
    def from_endpoints(cls, *, r_um, s0, s1):
        return cls(r_um=r_um, s0=s0, s_max=s1)

    @property
    def gradient(self):
        return (self.s1 - self.s0) / self.r_um

    @property
    def s_min(self):
        return min(self.s0, self.s1)

    @property
    def s_max(self):
        return max(self.s0, self.s1)

    def _get_s(self, x: np.ndarray):
        return self.s0 + (x / self.r_um) * (self.s1 - self.s0)


class Exponential(OneDimension):
    """S(x) doubles from s0 to 2 s0 across the interval."""

    def __init__(self, s0=0.0):
        super().__init__()
        if not np.isfinite(s0) or s0 < 0:
            raise ValueError("s0 must be finite and nonnegative.")
        self.name = 'Exponential'
        self.s0 = self.s_min = s0
        self.s_max = 2 * s0

    def _get_s(self, x: np.ndarray):
        frac_x = x / self.r_um
        return self.s0 * 2 ** (frac_x)


class Slab(OneDimension):
    """Constant field S(x) = level."""

    def __init__(self, level=0.5, *, r_um=100):
        super().__init__(r_um=r_um)
        if not np.isfinite(level) or level < 0:
            raise ValueError("level must be finite and nonnegative.")
        self.name = 'Slab'
        self.level = level
        self.s_min = self.s_max = level

    def _get_s(self, x: np.ndarray):
        if x.ndim == 0:
            return self.level
        return np.full_like(x, self.level, dtype=float)


class SlopeSlab(OneDimension):
    """Flat left half at s0, followed by a linear rise from the midpoint."""

    def __init__(self, *, r_um=100, s0=0.5, gradient=0.01):
        super().__init__(r_um=r_um)
        if not np.isfinite([s0, gradient]).all() or s0 < 0 or gradient < 0:
            raise ValueError("s0 and gradient must be finite and nonnegative.")
        self.name = 'SlopeSlab'
        self.s0 = self.s_min = s0
        self.gradient = gradient
        self.s_max = s0 + gradient * self.midpoint

    def _get_s(self, x: np.ndarray):
        return self.s0 + self.gradient * np.maximum(x - self.midpoint, 0.)


class Jump(OneDimension):
    """ _- """

    s_min = 0.5

    def __init__(self, ):
        super().__init__()
        self.name = 'Jump'

    def _get_s(self, x: np.ndarray):
        return np.where(x / self.r_um > 0.75, 1.0, 0.5)


class Dot(OneDimension):
    """ _--_ """

    def __init__(self, ):
        super().__init__()
        self.name = 'Dot'

    def _get_s(self, x: np.ndarray):
        """Unit plateau from 45% to 55% of the domain, zero elsewhere."""
        frac_x = x / self.r_um
        return np.where((frac_x >= 0.45) & (frac_x <= 0.55), 1.0, 0)


class SpikeSlab(OneDimension):
    r""" _/\_ """

    def __init__(self, ):
        super().__init__()
        self.name = 'SpikeSlab'

    def _get_s(self, x: np.ndarray):
        frac_x = x / self.r_um
        return np.interp(frac_x, [0.3, 0.5, 0.7], [0.0, 1, 0.0])


class TwoDimension(Environment):
    def __init__(self, config):
        super().__init__()
        self.s_max = config.s_max
        if not np.isfinite(self.s_max) or self.s_max < 0:
            raise ValueError("s_max must be finite and nonnegative.")
        self.r = config.r_um

    def get_s(self, xy: np.ndarray):
        """Return the physical field, including any zero-concentration regions."""
        return np.clip(self._get_s(xy), self.s_min, self.s_max)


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
        # A convex quadratic may attain its minimum inside the disk.
        x = [-self.r, self.r]
        if self.curvature < 0:
            x.append(np.clip(self.slope / self.curvature, -self.r, self.r))
        self.s_min = self.get_s(np.array([x, np.zeros_like(x)])).min()

    def _get_s(self, xy: np.ndarray):
        x = np.asarray(xy[0], dtype=float)
        return self.offset + self.slope * x - 0.5 * self.curvature * x ** 2

    def get_grad(self, xy: np.ndarray):
        # Use zero on the plateaus, including the clipping thresholds.
        xy = np.asarray(xy, dtype=float)
        s = self._get_s(xy)
        interior = (0 < s) & (s < self.s_max)
        grad = np.zeros_like(xy)
        grad[0] = np.where(interior, self.slope - self.curvature * xy[0], 0.0)
        return grad


class SpikeAndSlab(Circle):
    """Disjoint, continuously differentiable peaks on a flat background."""

    def __init__(self, config: configs.SpikeAndSlab):
        super().__init__(config)
        self.name = 'Spike and slab'
        self.base = self.s_min = config.base
        self.peaks = (
            (config.local_x, config.local_radius, config.local_height),
            (config.global_x, config.global_radius, self.s_max),
        )
        if not 0 <= self.base < config.local_height < self.s_max:
            raise ValueError('Require 0 <= base < local_height < s_max.')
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
        self.s_min = self._get_s(np.array([self.r, 0.]))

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
        self.s_min = min(self.s_max, sigmoid(0., self.k, self.r_attr, self.r),
                         sigmoid(self.r, self.k, self.r_attr, self.r))

    def _get_s(self, xy: np.ndarray):
        rho = get_rho(xy)

        return sigmoid(rho, self.k, self.r_attr, self.r)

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
        return self.s_max * s_norm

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

        return self.s_max * s_norm

    def get_grad(self, xy: np.ndarray):
        xy = np.asarray(xy, dtype=float)
        x, y = xy

        # Use self.r here to match the current _get_s().
        scale = self.r
        raw_s = self.s_max * (
                0.5 + (y ** 2 - x ** 2) / (2.0 * scale ** 2)
        )
        grad = self.s_max * np.array([-x, y]) / scale ** 2


class Hotpot(Sigmoid):
    """The added radial term is nonnegative and vanishes at both endpoints."""

    def __init__(self, config: configs.Hotpot):
        super().__init__(config)
        self.name = 'Hotpot'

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
