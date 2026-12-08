from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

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
    elif isinstance(config, configs.Gaussian):
        env = Gaussian(config)
    elif isinstance(config, configs.Quadratic):
        env = Quadratic(config)
    elif isinstance(config, configs.Saddle):
        env = Saddle(config)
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

    def __init__(self, config: configs.EnvironmentConfig):
        """
        A petri dish environment. Contains s, an attractant for bacteria.
        r: radius (um)
        :param config:
        """
        self.name = ''
        self.r = config.r_um
        self.s_max = config.s_max
        if self.s_max < self.S_BASE:
            raise ValueError(
                f's_max must be at least the S base of {self.S_BASE}, '
                f'got {self.s_max}'
            )

    def get_s(self, xy: np.ndarray):
        """Return concentration bounded by the shared base and ``s_max``."""
        # raise NotImplementedError
        s = self._get_s(xy)
        return np.clip(s, self.S_BASE, self.s_max)

    def _get_s(self, *args, **kwargs):
        """Calculate the environment-specific, unpadded concentration."""
        raise NotImplementedError

    def change_s(self, c, action):
        pass

    def get_grad(self, xy: np.ndarray):
        raise NotImplementedError


class Circle(Environment):
    def __init__(self, config):
        super().__init__(config)

    def _validate_rho(self, rho: np.ndarray):
        # rho = np.asarray(rho, dtype=float)
        frac_r = rho / self.r
        tolerance = 10 * np.finfo(float).eps
        if np.any(frac_r > 1 + tolerance) or np.any(frac_r < -tolerance):
            raise ValueError(f'frac_r has elements not in [0, 1], check Interface bound()')
        return None

    def _plot_env(self, get_s, title, *, show=True):

        coordinates = np.linspace(-self.r, self.r, 301)
        x, y = np.meshgrid(coordinates, coordinates)
        rho = np.hypot(x, y)
        inside = rho <= self.r

        s = np.full_like(rho, np.nan)
        s[inside] = get_s(x[inside], y[inside])

        cmap = plt.colormaps['viridis'].copy()
        cmap.set_bad('white')

        fig, ax = plt.subplots(figsize=(6, 5))
        image = ax.imshow(
            np.ma.masked_invalid(s),
            extent=(-self.r, self.r, -self.r, self.r),
            origin='lower',
            cmap=cmap,
            vmin=0,
            vmax=self.s_max,
        )
        ax.add_patch(plt.Circle((0, 0), self.r, fill=False, color='black'))
        ax.set(
            aspect='equal',
            xlabel='x (um)',
            ylabel='y (um)',
            title=title,
        )
        fig.colorbar(image, ax=ax, label='Attractant S')
        fig.tight_layout()

        if show:
            plt.show()

        return fig, ax


class Square(Environment):
    def __init__(self, config):
        super().__init__(config)

    def get_s(self, xy):
        raise NotImplementedError


######***######

class Linear(Circle):
    def __init__(self, config):
        super().__init__(config)
        self.name = 'Linear'

    def _get_s(self, xy: np.ndarray):
        rho = get_rho(xy)
        frac_r = rho / self.r
        return (1.0 - frac_r) * self.s_max

    def plot_env(self, *, show=True):
        return self._plot_env(
            lambda x, y: self.get_s(np.hypot(x, y)),
            'Linear',
            show=show,
        )

    def get_grad(self, xy: np.ndarray):
        # rho = get_rho(xy)
        rho, theta = cart_to_pol(xy)
        grad_r = np.ones_like(rho) * (-1) * self.s_max / self.r
        grad_r[rho == 0] = 0
        dx, dy = pol_to_cart(np.array([grad_r, theta]))

        return np.array([dx, dy])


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

        return self.s_max * np.exp(-num/denom)

    def get_grad(self, xy: np.ndarray):

        s = self._get_s(xy) # TODO: no clipping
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

        # scale = self.k * self.r
        # normalized_s = 0.5 + (y ** 2 - x ** 2) / (2 * scale ** 2)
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

    cfgs = [lin_cfg, sig_cfg, gs_cfg, quad_cfg, sad_cfg]
    cfgs = [hot_cfg]
    for cfg in cfgs:
        env = build_env(cfg)
        fig, ax = plt.subplots(1, 1)
        graphics.plot_env(env, ax)
        plt.show()


if __name__ == "__main__":
    main()
