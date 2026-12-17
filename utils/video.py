"""Render simulation recordings with the PixiJS scene in pixijs/."""

import base64
import io
import json
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.image import imsave

PIXI_DIR = Path(__file__).resolve().parents[1] / 'pixijs'
FPS = 30
FIELD_COLORS = LinearSegmentedColormap.from_list('attractant', ['#142d48', '#146576', '#47bca9'])


def _field_image(values, s_max):
    """Encode a concentration map or its color scale as a transparent PNG."""
    buffer = io.BytesIO()
    imsave(buffer, values, format='png', origin='upper', cmap=FIELD_COLORS, vmin=0, vmax=s_max)
    return 'data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode('ascii')


def _landscape(env):
    # Sample the actual 2D field, including environments without radial symmetry.
    axis = np.linspace(-env.r, env.r, 768)
    x, y = np.meshgrid(axis, axis[::-1])
    inside = np.hypot(x, y) <= env.r
    field = np.full_like(x, np.nan)
    field[inside] = env.get_s(np.array([x[inside], y[inside]]))
    return _field_image(field, env.s_max)


def _frames(time, data):
    """Sample positions, motor states and population statistics at the same instants."""
    time = np.asarray(time, dtype=float)
    if time.ndim != 1 or time.size < 2 or not np.all(np.isfinite(time)) or np.any(np.diff(time) <= 0):
        raise ValueError('Expected at least two strictly increasing times in seconds.')

    s, c, cw = data['s'], data['c'], data['cw']
    if s.ndim != 2 or s.shape[0] != time.size or s.shape[1] == 0:
        raise ValueError('Video requires per-bacterium recordings. Use RecordConfig(metric=None).')
    if cw.shape != s.shape or c.shape != (time.size, 2, s.shape[1]):
        raise ValueError('Expected s and cw with shape (time, n) and c with shape (time, 2, n).')

    # The midpoints separate neighboring samples. Include both endpoints of the run.
    count = max(2, round((time[-1] - time[0]) * FPS))
    frame_times = np.linspace(time[0], time[-1], count)
    index = np.searchsorted((time[:-1] + time[1:]) / 2, frame_times)
    return {
        'time': time[index].tolist(),
        'positions': c[index].tolist(),
        'tumbling': cw[index].tolist(),
        'meanS': s[index].mean(axis=1).tolist(),
        'pTumble': cw[index].mean(axis=1).tolist(),
    }


def chemotaxis(time, env, data, *, output_dir='artifacts', filename='chemotaxis.mp4'):
    """Save an MP4 from run_chemotaxis output and return its path.

    Supply time in seconds and record with metric=None. Requires Node.js, FFmpeg
    and a one-time `npm ci --prefix pixijs` from the repository root.
    """
    for program in ('node', 'ffmpeg'):
        if not shutil.which(program):
            raise RuntimeError(f'Install {program} to render a chemotaxis video.')
    if not all((PIXI_DIR / 'node_modules' / pkg).is_dir() for pkg in ('pixi.js', 'puppeteer')):
        raise RuntimeError('Install the video dependencies with "npm ci --prefix pixijs".')

    scene = {
        **_frames(time, data),
        'fps': FPS,
        'radius': env.r,
        'fieldName': env.name,
        'field': _landscape(env),
        'sMax': env.s_max,
        'scale': _field_image(np.linspace(0, env.s_max, 256)[None, :], env.s_max),
    }
    output = Path(output_dir) / filename
    output.parent.mkdir(parents=True, exist_ok=True)
    # Keep the previous movie intact if rendering or encoding fails.
    with TemporaryDirectory(dir=output.parent) as tmp:
        movie = Path(tmp) / output.name
        subprocess.run(
            ['node', PIXI_DIR / 'render_video.mjs', movie],
            input=json.dumps(scene, allow_nan=False), text=True, check=True,
        )
        movie.replace(output)
    return output
