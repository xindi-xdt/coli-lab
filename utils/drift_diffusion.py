"""Population transport on a finite 1D interval with impermeable walls."""

import numpy as np
from scipy.fft import dct, idct
from scipy.linalg import expm
from scipy.optimize import least_squares
from scipy.sparse import diags, eye
from scipy.sparse.linalg import factorized
from scipy.special import exprel


def _recording_grid(sim, duration, interval):
    stride = round(interval / sim.dt)
    frames = round(duration / interval)
    if (sim.unit != 's' or stride < 1 or not np.isclose(stride * sim.dt, interval)
            or frames < 1 or not np.isclose(frames * interval, duration)):
        raise ValueError('Use seconds with an integer number of steps and samples.')
    return np.arange(frames + 1) * interval, stride


def _at_wall(sim):
    return (sim.agent_x <= 0) | (sim.agent_x >= sim.env.r_um)


def record_gain(sim, duration, *, interval=0.2, n_traces=0, score_field=None):
    """Measure gain on a common field, optionally distinct from the sensed field."""
    if not 0 <= n_traces <= sim.N or sim.N < 2:
        raise ValueError("Use at least two agents and at most one trace per agent.")
    time, stride = _recording_grid(sim, duration, interval)
    field = sim.env if score_field is None else score_field
    initial = field.get_s(sim.agent_x)
    traces = np.empty((len(time), n_traces), dtype=np.float32)
    mean = np.empty(len(time))
    variance = np.empty(len(time))
    touched = _at_wall(sim)
    for i in range(len(time)):
        if i:
            for _ in range(stride):
                sim.advance()
                touched |= _at_wall(sim)
        gain = field.get_s(sim.agent_x) - initial
        mean[i] = gain.mean()
        variance[i] = gain.var(ddof=1)
        traces[i] = sim.agent_x[:n_traces]
    return dict(time=time, traces=traces, mean=mean, variance=variance,
                wall_agents=int(touched.sum()))


def record_transport_summary(sim, duration, edges, interval=1.0):
    """Stream 1D moments and bin counts, counting contiguous wall stays once."""
    time, stride = _recording_grid(sim, duration, interval)
    counts = np.empty((len(time), len(edges) - 1), dtype=int)
    mean = np.empty_like(time, dtype=float)
    variance = np.empty_like(mean)
    at_wall = _at_wall(sim)
    touched = at_wall.copy()
    contacts = int(at_wall.sum())
    for i in range(len(time)):
        if i:
            for _ in range(stride):
                sim.advance()
                now = _at_wall(sim)
                contacts += np.count_nonzero(now & ~at_wall)
                touched |= now
                at_wall = now
        counts[i] = np.histogram(sim.agent_x, edges)[0]
        mean[i] = sim.agent_x.mean()
        variance[i] = sim.agent_x.var()
    if not np.all(counts.sum(axis=1) == sim.N):
        raise ValueError("The grid must cover all observations.")
    return dict(time=time, counts=counts, mean=mean, variance=variance,
                wall_agents=int(touched.sum()), wall_contacts=int(contacts))


def record_positions(sim, duration, interval=1.0, *, return_wall_hits=False):
    """Sample positions, optionally tracking which agents touch a wall at any step."""
    time, stride = _recording_grid(sim, duration, interval)
    positions = np.empty((len(time), sim.N))
    positions[0] = sim.agent_x
    if return_wall_hits:
        hit = _at_wall(sim)
    for row in positions[1:]:
        for _ in range(stride):
            sim.advance()
            if return_wall_hits:
                hit |= _at_wall(sim)
        row[:] = sim.agent_x
    if return_wall_hits:
        return time, positions, hit
    return time, positions


def cell_masses(time, edges, v, D, *, x0=0):
    """Solve p_t = -∂x(v p - D ∂x p) with zero flux and a point start at x0.

    v can be a scalar or one velocity per interior cell face. Each
    interior face exchanges mass in both directions. Exponential fitting of
    the flux preserves the exact equilibrium ratio exp(v * dx / D).
    """
    dx = edges[1] - edges[0]
    dt = time[1] - time[0]
    if D <= 0 or dx <= 0 or dt <= 0 or edges[0] != 0 or time[0] != 0:
        raise ValueError('Use positive D and increasing grids starting at zero.')
    if not np.allclose(np.diff(edges), dx) or not np.allclose(np.diff(time), dt):
        raise ValueError('Space and time grids must be uniform.')

    n = len(edges) - 1
    right = D / dx**2 / exprel(-v * dx / D)
    left = D / dx**2 / exprel(v * dx / D)
    # No transitions through the two exterior faces.
    rates = diags([right, left], [-1, 1], shape=(n, n), format='csc')
    rates -= diags(np.asarray(rates.sum(axis=0)).ravel())
    if not 0 <= x0 <= edges[-1]:
        raise ValueError('Initial position is outside the interval.')
    mass = np.zeros((len(time), n))
    # Split an interior point between centers to preserve its mean.
    index = np.clip(x0 / dx - 0.5, 0, n - 1)
    j = int(index)
    mass[0, j] = 1 - (index - j)
    mass[0, min(j + 1, n - 1)] += index - j
    if np.all(np.asarray(v) == 0):
        # Cosine modes diagonalize pure diffusion with reflecting walls.
        # This remains accurate even for very fast diffusion in the null fit.
        decay = 4 * D / dx**2 * np.sin(np.pi * np.arange(n) / (2 * n))**2
        mass[1:] = idct(dct(mass[0]) * np.exp(-np.outer(time[1:], decay)))
        return mass
    if n <= 800:
        transition = expm(dt * rates.toarray())
        for i in range(1, len(time)):
            mass[i] = transition @ mass[i - 1]
        return mass

    # Reuse a tridiagonal factorization on larger grids. Four implicit half
    # steps damp the initial point source before Crank–Nicolson stepping.
    steps = int(np.ceil(dt / 0.025))
    solve = factorized((eye(n) - (dt / (2 * steps)) * rates).tocsc())
    p = mass[0]
    for i in range(1, len(time)):
        for k in range(steps):
            p = solve(solve(p)) if i == 1 and k < 2 else 2 * solve(p) - p
        mass[i] = p
    return mass


def equilibrium_masses(edges, v, D):
    """Zero-flux equilibrium for constant or face-dependent velocity."""
    if D <= 0:
        raise ValueError('Diffusion must be positive.')
    if np.ndim(v):
        # The face flux vanishes when p[j+1] / p[j] = exp(v[j] * dx / D).
        dx = np.diff(edges)
        if np.shape(v) != (len(dx) - 1,) or not np.allclose(dx, dx[0]):
            raise ValueError('Use one velocity per interior face on a uniform grid.')
        log_mass = np.r_[0.0, np.cumsum(v * dx[0] / D)]
        weights = np.exp(log_mass - log_mass.max())
        return weights / weights.sum()
    if v == 0:
        return np.diff(edges) / (edges[-1] - edges[0])
    # Shift the exponent to avoid overflow for strongly directed motion.
    origin = edges[-1] if v > 0 else edges[0]
    weights = np.diff(np.expm1((edges - origin) * (v / D)))
    return weights / weights.sum()


def empirical_masses(positions, edges):
    """Convert (time, agent) positions to probabilities, retaining wall hits."""
    counts = np.array([np.histogram(x, bins=edges)[0] for x in positions])
    if not np.all(counts.sum(axis=1) == positions.shape[1]):
        raise ValueError('The grid must cover all observations.')
    return counts / positions.shape[1]


def wasserstein_1d(edges, mass, reference):
    """Return W1 in position units for each row, placing bin masses at centers.

    The reference can be one equilibrium distribution or one row per time.
    """
    centers = (edges[:-1] + edges[1:]) / 2
    cdf_gap = np.cumsum(mass - reference, axis=-1)
    return np.abs(cdf_gap[..., :-1]) @ np.diff(centers)


def transport_error(edges, predicted, observed):
    """Mean 1D Wasserstein distance between binned distributions after t=0."""
    return wasserstein_1d(edges, predicted[1:], observed[1:]).mean()


def drift_velocity(v, profile=1.0, speed_limit=None):
    """Scale a drift profile, optionally bounding its magnitude by the run speed."""
    velocity = v * profile
    if speed_limit is None:
        return velocity
    if speed_limit <= 0:
        raise ValueError('Run speed must be positive.')
    return np.clip(velocity, -speed_limit, speed_limit)


def fit_transport(time, edges, observed, *, zero_drift=False, x0=0, profile=1.0,
                  initial_v=0.0, speed_limit=None):
    """Fit v * profile and positive D by transient spatial CDF least squares."""
    def residual(params):
        v = 0.0 if zero_drift else params[0]
        D = np.exp(params[-1])
        velocity = drift_velocity(v, profile, speed_limit)
        error = cell_masses(time, edges, velocity, D, x0=x0) - observed
        return error[1:].cumsum(axis=1)[:, :-1].ravel()

    initial = [0.0] if zero_drift else [initial_v, 0.0]
    result = least_squares(residual, initial)
    if not result.success:
        raise RuntimeError(result.message)
    return (0.0 if zero_drift else result.x[0]), np.exp(result.x[-1])
