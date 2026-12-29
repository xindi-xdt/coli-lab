"""Step responses and bounded 1D transport for the AIF controllers."""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

experiment_dir = Path(__file__).resolve().parent
data_path = experiment_dir / "data"
plot_path = experiment_dir / "artifacts"

if not __package__:
    sys.path.insert(0, str(experiment_dir.parents[1]))

from utils import configs, environment, interface
from utils import drift_diffusion as dd
from utils.chemotaxis import adaptation_step, first_run_durations, step_run_response


CLOCK = configs.TimeConfig(t=100, dt=0.001, unit="s")
MOTION = configs.InterfaceConfig(random_c0=False, speed_um_per_s=10, random_hd_sign=True)
N = 5000
CONTROLLERS = {"AIF1": configs.AIF1(N=N), "AIF2": configs.AIF2(N=N), "AIF3": configs.AIF3(N=N)}
LENGTH = 700.0
GRADIENT = 0.01
SLOPE = environment.Slope(r_um=LENGTH, s0=environment.Environment.S_BASE, gradient=GRADIENT)
START = SLOPE.midpoint
S_MAX = SLOPE.s_max
S_START = SLOPE.get_s(START)
SLAB = environment.Slab(r_um=LENGTH, level=S_START)
STEPS = np.array([-0.5, 0.0, 0.5, 1.0])
SNAPSHOTS = (0, 10, 50, 100)
EDGES = np.arange(int(LENGTH) + 1, dtype=float)
BIN_WIDTH = 20  # Number of 1 µm cells per displayed bin.
SUMMARY_DIR = data_path / f"exp0_N{N}_{LENGTH:g}um"


def population_record(name, field, seed):
    """Keep cross-sectional summaries instead of individual trajectories."""
    env = {"Slab": SLAB, "Slope": SLOPE}[field]
    sim = interface.Interface1D(env, CONTROLLERS[name], MOTION, CLOCK, seed=seed, x0=START)
    np.testing.assert_allclose(sim.get_s(), S_START)
    return dd.record_transport_summary(sim, CLOCK.t, EDGES)


def simulate_population(name, field):
    """Fit on seed 0 and score on seed 1. Discard fine histograms after fitting."""
    train = population_record(name, field, 0)
    test = population_record(name, field, 1)
    time = test["time"]
    observed = train["counts"] / N
    v, D = dd.fit_transport(time, EDGES, observed, x0=START)
    _, D0 = dd.fit_transport(time, EDGES, observed, x0=START, zero_drift=True)
    mass = dd.cell_masses(time, EDGES, v, D, x0=START)
    null = dd.cell_masses(time, EDGES, 0., D0, x0=START)
    validation = test["counts"] / N
    stats = dict(v_um_s=v, D_um2_s=D, D0_um2_s=D0,
                 W1_um=dd.transport_error(EDGES, mass, validation),
                 W1_zero_um=dd.transport_error(EDGES, null, validation),
                 wall_agents=[train["wall_agents"], test["wall_agents"]],
                 wall_contacts=[train["wall_contacts"], test["wall_contacts"]])
    rows = np.searchsorted(time, SNAPSHOTS)
    counts = test["counts"][rows].reshape(len(rows), -1, BIN_WIDTH).sum(axis=2)
    SUMMARY_DIR.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(SUMMARY_DIR / f"{name}_{field}.npz", mean=test["mean"],
                        variance=test["variance"], counts=counts, stats=json.dumps(stats),
                        speed=MOTION.speed_um_per_s, gradient=GRADIENT, dt=CLOCK.dt, n=N,
                        s0=SLOPE.s0 if field == "Slope" else SLAB.level)
    return stats


def motor_trial(name):
    """Apply the steps concurrently from S=1, keeping every target positive."""
    time, cw, starts, runs = step_run_response(CONTROLLERS[name], STEPS, dt=CLOCK.dt)
    if not np.isfinite(runs).all():
        raise ValueError("At least one run did not finish.")
    return time, cw, starts, runs


def directional_runs(name):
    """First downhill, flat and uphill CCW durations from the adapted midpoint."""
    rates = np.array([-1., 0., 1.]) * MOTION.speed_um_per_s * GRADIENT
    return first_run_durations(CONTROLLERS[name], S_START, rates, dt=CLOCK.dt)


def load_population(name, field):
    """Reconstruct fitted curves and confidence bands from compact plot data."""
    with np.load(SUMMARY_DIR / f"{name}_{field}.npz") as data:
        np.testing.assert_equal(data["s0"].item(), SLOPE.s0 if field == "Slope" else SLAB.level)
        np.testing.assert_allclose([data["speed"], data["gradient"], data["dt"], data["n"]],
                                   [MOTION.speed_um_per_s, GRADIENT, CLOCK.dt, N])
        stats = json.loads(data["stats"].item())
        counts, mean, variance = data["counts"], data["mean"], data["variance"]
    time = np.arange(CLOCK.t + 1, dtype=float)
    mass = dd.cell_masses(time, EDGES, stats["v_um_s"], stats["D_um2_s"], x0=START)
    centers = (EDGES[1:] + EDGES[:-1]) / 2
    fit_mean = mass @ centers
    fit_var = mass @ centers**2 - fit_mean**2
    fit_var[0] = 0.  # Point start split between two numerical cells.
    return dict(time=time, displacement=mean - START, variance=variance,
                halfwidth=1.96 * np.sqrt(variance / (N - 1)), counts=counts,
                mass=mass, mean=fit_mean, var=fit_var, stats=stats)


RANGE_CLOCK = configs.TimeConfig(t=200, dt=CLOCK.dt, unit="s")
RANGE_START = SLOPE.midpoint
BASELINES = (0.01, 1., 100.)
RANGE_DIR = data_path / f"exp1_SlopeSlab_N{N}_{LENGTH:g}um_x{RANGE_START:g}"


def operation_trial(name, s0, seed, *, simulate=False):
    """Run or load one baseline, keeping the first 100 paths on seed 1 for panel A."""
    if s0 is not None and s0 <= 0:
        raise ValueError("Use a positive baseline or None for the flat control.")
    label = "flat" if s0 is None else f"s0_{s0:g}"
    path = RANGE_DIR / f"{name}_{label}_seed{seed}.npz"
    if simulate or not path.is_file():
        field = environment.SlopeSlab(r_um=LENGTH, s0=0. if s0 is None else s0, gradient=GRADIENT)
        env = SLAB if s0 is None else field
        sim = interface.Interface1D(env, CONTROLLERS[name], MOTION, RANGE_CLOCK,
                                    seed=seed, x0=RANGE_START)
        n_traces = 100 if seed == 1 and s0 in BASELINES else 0
        record = dd.record_gain(sim, RANGE_CLOCK.t, n_traces=n_traces, score_field=field)
        RANGE_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **record, s0=env.get_s(RANGE_START), x0=RANGE_START,
                            seed=seed, n=sim.N, length=LENGTH,
                            gradient=GRADIENT, speed=MOTION.speed_um_per_s, dt=sim.dt)
    with np.load(path) as data:
        np.testing.assert_equal(data["s0"].item(), S_START if s0 is None else s0)
        np.testing.assert_allclose(
            [data["x0"], data["seed"], data["n"], data["length"], data["gradient"],
             data["speed"], data["dt"], data["time"][-1]],
            [RANGE_START, seed, N, LENGTH, GRADIENT,
             MOTION.speed_um_per_s, CLOCK.dt, RANGE_CLOCK.t])
        return {key: data[key] for key in ("time", "traces", "mean", "variance", "wall_agents")}


def operation_range(name, *, simulate=False):
    """Compare population gains at fixed slope, pooling two equal-sized seeds."""
    results = {}
    for s0 in (*BASELINES, None):
        trials = [operation_trial(name, s0, seed, simulate=simulate) for seed in (0, 1)]
        means = np.stack([trial["mean"] for trial in trials])
        mean = means.mean(axis=0)
        # Sum the within-seed and between-seed squared deviations at each time.
        within = (N - 1) * sum(trial["variance"] for trial in trials)
        between = N * ((means - mean) ** 2).sum(axis=0)
        variance = (within + between) / (2 * N - 1)
        results[s0] = dict(time=trials[1]["time"], traces=trials[1]["traces"], mean=mean,
                           halfwidth=1.96 * np.sqrt(variance / (2 * N)),
                           endpoints=means[:, -1],
                           wall_agents=sum(int(trial["wall_agents"]) for trial in trials))
    return results


def print_operation_range(name, results):
    print(f"{name} at {RANGE_CLOCK.t:g} s    Mean ΔS by seed      Pooled mean [95% CI]     Wall agents")
    for s0, trial in results.items():
        m, h = trial["mean"][-1], trial["halfwidth"][-1]
        a, b = trial["endpoints"]
        label = "Flat input" if s0 is None else f"s₀ = {s0:g}"
        print(f"{label:12}    {a:6.3f}  {b:6.3f}       "
              f"{m:6.3f} [{m-h:.3f}, {m+h:.3f}]      {trial['wall_agents']:3d} / {2*N:,}")


def baseline_steps():
    """Compare adaptation to a fixed step with motor timing on the actual slope."""
    levels = np.array(BASELINES)
    rate = MOTION.speed_um_per_s * GRADIENT
    delta = rate * 1.0  # Concentration gained in one second uphill.
    results = {}
    for name, cfg in CONTROLLERS.items():
        time, k, activity = adaptation_step(cfg, levels, delta, duration=RANGE_CLOCK.t, dt=CLOCK.dt)
        change = k - k[0]
        reached = change >= delta / 2
        half_time = np.where(reached.any(axis=0), time[reached.argmax(axis=0)], np.nan)
        runs = first_run_durations(cfg, levels[:, None], [0., rate], dt=CLOCK.dt)
        fine = first_run_durations(cfg, levels[:, None], [0., rate], dt=CLOCK.dt / 5)
        if not (np.isfinite(runs).all() and np.isfinite(fine).all()):
            raise ValueError("A first run exceeded the ramp observation window.")
        results[name] = dict(time=time, k=k, error=cfg.i_st - activity, half_time=half_time,
                             runs=runs, fine_runs=fine, delta=delta)
    return results


def print_baseline_steps(results):
    """Report the step response and the separate uphill minus flat ramp contrast."""
    dt_ms = 1000 * CLOCK.dt
    print("                 Fixed step                             Ramp ΔT (ms)")
    print(f"Model     s₀     Initial error    t½ (s)   ΔK at Tflat   {dt_ms:g} ms dt   {dt_ms/5:g} ms dt")
    for name, trial in results.items():
        for j, s0 in enumerate(BASELINES):
            flat, up = trial["runs"][j]
            flat_fine, up_fine = trial["fine_runs"][j]
            end = round(flat / CLOCK.dt)
            change = trial["k"][end, j] - trial["k"][0, j]
            print(f"{name}  {s0:6g}     {trial['error'][1, j]:.6f}    "
                  f"{trial['half_time'][j]:8.3f}     {change:.6f}    "
                  f"{1000*(up-flat):7.1f}   {1000*(up_fine-flat_fine):6.1f}")


def baseline_check(dt=0.001):
    """Compare matched absolute and fractional ramps with a flat control."""
    levels = np.array([0.25, 1.0, 4.0])
    signs = np.array([-1, 0, 1])
    ramps = {"Fixed absolute change": 0.1, "Fixed fractional change": 0.1 * levels[:, None]}
    trials = {}
    for label, rate in ramps.items():
        trials[label] = {}
        for name, cfg in CONTROLLERS.items():
            runs = first_run_durations(cfg, levels[:, None], signs * rate, dt=dt)
            if not np.isfinite(runs).all():
                raise ValueError("A run was censored. Check the horizon before comparing durations.")
            trials[label][name] = runs
    return levels, trials


def plot_baseline_check(levels, trials):
    """Show the directional difference on a common scale across panels."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True, layout="constrained")
    styles = {"AIF1": ("#006e70", "o", 10), "AIF2": ("#b44516", "s", 5),
              "AIF3": ("#6043a0", "^", 7)}
    for ax, (label, models) in zip(axes, trials.items()):
        for name, runs in models.items():
            color, marker, size = styles[name]
            delta_ms = 1000 * (runs[:, 2] - runs[:, 0])
            ax.plot(levels, delta_ms, color=color, marker=marker, label=name, lw=2,
                    markersize=size, markerfacecolor="white", markeredgewidth=1.8)
        ax.set(xscale="log", title=label, xlabel="Starting concentration $S_0$")
        ax.set_xticks(levels, [f"{level:g}" for level in levels])
        ax.minorticks_off()
        ax.axhline(0, lw=0.8, color="0.4")
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Uphill − downhill run time (ms)")
    axes[1].legend(frameon=False)
    return fig


INK = "#183246"
TEAL = "#007575"
ORANGE = "#c24b16"
BASELINE_COLORS = {.01: TEAL, 1.: ORANGE, 100.: "#3765a2", None: "#49545d"}


def panel(ax, title):
    ax.set_title(title, loc="left", color=INK, fontsize=11, weight="bold", pad=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#a7b6bd")
    ax.tick_params(labelsize=9, color="#a7b6bd")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e5ebee", lw=0.75)


def plot_baseline_steps(results):
    """Compare a common input step with adaptation and motor activity."""
    n = len(results)
    fig = plt.figure(figsize=(4.8 * n, 8.4), layout="constrained")
    grid = fig.add_gridspec(3, n, height_ratios=(.42, 1, 1))
    delta = next(iter(results.values()))["delta"]
    fig.suptitle("Adaptation to the same absolute step", fontsize=16, color=INK, weight="bold")
    signal = fig.add_subplot(grid[0, :])
    panel(signal, "A    Input shared by all controllers")
    signal.step([-1, 0, 10], [0, delta, delta], where="post", color=INK, lw=2)
    signal.set(xlim=(-1, 10), ylim=(-.15 * delta, 1.35 * delta), yticks=[0, delta],
               ylabel="S − s₀", xlabel="Time relative to step (s)")
    signal.text(9.9, delta * .67, f"Held for {RANGE_CLOCK.t:g} s", ha="right", color=INK)
    for col, (name, trial) in enumerate(results.items()):
        top = fig.add_subplot(grid[1, col])
        bottom = fig.add_subplot(grid[2, col])
        panel(top, f"B{col+1}    {name} adaptation")
        panel(bottom, f"C{col+1}    {name} motor input deficit")
        if col == 0:
            top.set_ylabel("Change in K")
            bottom.set_ylabel(r"$i_{\rm st} - i$")
        time = trial["time"][1:]
        flat = trial["runs"][0, 0]
        top.set(xscale="log", xlim=(time[0], time[-1]), xlabel="Time after step (s)")
        top.set_xticks([.001, .01, .1, 1, 10, 100], ["0.001", "0.01", "0.1", "1", "10", "100"])
        top.minorticks_off()
        top.axvline(flat, color=INK, lw=1, ls=":")
        bottom.axvline(flat, color=INK, lw=1, ls=":")
        top.axhline(delta, color=INK, ls="--", lw=1)
        for j, s0 in enumerate(BASELINES):
            color = BASELINE_COLORS[s0]
            k = trial["k"][:, j]
            top.plot(time, k[1:] - k[0], lw=2, color=color, label=f"s₀ = {s0:g}")
            top.scatter(trial["half_time"][j], delta / 2, color=color, s=28, zorder=3)
            bottom.plot(time, trial["error"][1:, j], lw=2, color=color)
        top.set(ylim=(-.005, 1.08 * delta))
        bottom.set(xlim=(0, 10), ylim=(-.01, .53), xlabel="Time after step (s)")
        if col == 0:
            signal.legend(*top.get_legend_handles_labels(), loc="lower right",
                          frameon=False, ncol=3, fontsize=8)
        if np.allclose(trial["error"], trial["error"][:, :1]):
            # The three traces coincide for the linear sensor.
            for ax in (top, bottom):
                ax.text(.96, .72, "All baselines overlap", transform=ax.transAxes,
                        ha="right", color=INK, fontsize=9)
            continue
        # Magnify the small high-baseline signal of the Hill sensor.
        inset = bottom.inset_axes([.66, .33, .30, .39])
        inset.plot(time, trial["error"][1:, -1], color=BASELINE_COLORS[BASELINES[-1]], lw=1.8)
        inset.set(xlim=(0, time[-1]), ylim=(0, .0016), xticks=[0, 100, 200], yticks=[0, .00075, .0015])
        inset.set_yticklabels(["0", "0.00075", "0.00150"])
        inset.set_title(f"s₀ = {BASELINES[-1]:g} over {time[-1]:g} s", color=INK, fontsize=9)
        inset.tick_params(labelsize=8)
        inset.spines[["top", "right"]].set_visible(False)
    fig.supxlabel("Dots mark half the change in K     •     Dashed line marks the step size"
                  f"     •     Dotted line marks one flat run ({flat:g} s)", fontsize=10, color=INK)
    plot_path.mkdir(exist_ok=True)
    fig.savefig(plot_path / "exp1_baseline_steps.png", dpi=160)
    return fig


def plot_operation_range(name, results):
    """Show individual paths, mean gains and the landscapes sensed by the agents."""
    colors = BASELINE_COLORS
    fig = plt.figure(figsize=(12, 10.3), layout="constrained")
    grid = fig.add_gridspec(3, 6, height_ratios=[1, 1, .6], hspace=.08, wspace=.08)
    fig.suptitle(f"{name}    |    Starting at the boundary between a plateau and a slope",
                 fontsize=16, weight="bold", color=INK)
    for j, s0 in enumerate(BASELINES):
        ax = fig.add_subplot(grid[0, 2*j:2*j+2])
        trial = results[s0]
        panel(ax, f"A{j+1}    s₀ = {s0:g}")
        ax.axhspan(0, RANGE_START, color="#eff3f6", zorder=-1)
        ax.axhline(RANGE_START, lw=1, ls="--", color=INK, zorder=3)
        ax.plot(trial["time"], trial["traces"], color=colors[s0], lw=.65, alpha=.26)
        ax.set(xlim=(0, RANGE_CLOCK.t), ylim=(0, LENGTH), yticks=[0, 175, 350, 525, 700],
               xlabel="Time (s)")
        if j == 0:
            ax.set_ylabel("Position x (µm)")

    history = fig.add_subplot(grid[1, :3])
    panel(history, "B1    Mean gain over time")
    overlap = all(np.allclose(results[s]["mean"], results[BASELINES[0]]["mean"])
                  for s in BASELINES[1:])
    for s0, trial in results.items():
        label = "Flat input" if s0 is None else f"s₀ = {s0:g}"
        if overlap and s0 in BASELINES:
            if s0 != BASELINES[0]:
                continue
            label = "All positive baselines"
        history.plot(trial["time"], trial["mean"], color=colors[s0], lw=1.9,
                     ls="--" if s0 is None else "-", label=label)
    history.set(xlim=(0, RANGE_CLOCK.t), ylim=(0, 1.4), xlabel="Time (s)", ylabel="Mean ΔS")
    history.legend(loc="upper left", ncol=2, frameon=False, fontsize=9)

    sweep = fig.add_subplot(grid[1, 3:])
    panel(sweep, "B2    Mean gain by starting concentration")
    sweep.set_xscale("log")
    sweep.set_xlim(.005, 200)
    levels = [s0 for s0 in results if s0 is not None]
    sweep.set_xticks(levels, [f"{s0:g}" for s0 in levels])
    sweep.set(xlabel="Starting concentration s₀", ylabel="Mean ΔS", ylim=(0, 1.4))
    control = results[None]
    y = [results[s]["mean"][-1] for s in levels]
    error = [results[s]["halfwidth"][-1] for s in levels]
    sweep.axhline(control["mean"][-1], color=ORANGE, lw=1, ls="--", alpha=.7)
    sweep.errorbar(levels, y, yerr=error, color=ORANGE, fmt="o", capsize=4,
                   ms=5, lw=1.4, label=f"{control['time'][-1]:g} s")
    sweep.legend(loc="upper right", frameon=False, fontsize=9)

    landscapes = grid[2, :].subgridspec(1, len(results))
    x = EDGES
    rise = GRADIENT * (LENGTH - RANGE_START)
    for j, s0 in enumerate(results):
        ax = fig.add_subplot(landscapes[j])
        env = SLAB if s0 is None else environment.SlopeSlab(r_um=LENGTH, s0=s0, gradient=GRADIENT)
        label = "Flat input" if s0 is None else f"s₀ = {s0:g}"
        panel(ax, f"C{j+1}    {label}")
        ax.axvspan(0, RANGE_START, color="#eff3f6", zorder=-1)
        ax.axvline(RANGE_START, color=INK, ls=":", lw=1)
        ax.plot(x, env.get_s(x), color=colors[s0], lw=2, ls="--" if s0 is None else "-")
        center = (env.s_min + env.s_max) / 2
        ticks = np.unique([env.s_min, env.s_max])
        ax.set_yticks(ticks, [f"{value:g}" for value in ticks])
        ax.set(xlim=(0, LENGTH), xticks=[0, RANGE_START, LENGTH], xlabel="Position x (µm)",
               ylim=(center - .6 * rise, center + .6 * rise))
        if j == 0:
            ax.set_ylabel("Concentration S(x)")

    fig.supxlabel("A    100 paths per panel, shaded region is flat      •      B    10,000 agents per level"
                  "      •      Bars show 95% intervals, dashed lines show flat input",
                  fontsize=9, color=INK)
    plot_path.mkdir(exist_ok=True)
    fig.savefig(plot_path / f"{name}_operation_range.png", dpi=160)
    return fig


def draw_motor(fig, grid, trial):
    """Align the step inputs with the motor-state bands on a shared time axis."""
    from matplotlib.patches import Patch

    time, cw, _, runs = trial
    rows = grid[0, :3].subgridspec(2, 1, height_ratios=[1, 3], hspace=0)
    signal = fig.add_subplot(rows[0])
    raster = fig.add_subplot(rows[1], sharex=signal)
    response = fig.add_subplot(grid[0, 3])
    panel(signal, "A    Step inputs and motor states")
    end = time[-1] + CLOCK.dt
    for delta in STEPS:
        signal.step([0, 1, end], [1, 1 + delta, 1 + delta], where="post",
                    color="black", linestyle="-", lw=1.1)
    signal.set(ylim=(.35, 2.15), yticks=1 + STEPS, ylabel="$S(t)$")
    signal.tick_params(axis="x", bottom=False, labelbottom=False)
    signal.spines[:].set_visible(False)
    signal.grid(False)
    panel(raster, "")
    for row, state in enumerate(cw.T):
        # Use exact transition times so narrow tumbles survive downsampling.
        edges = np.flatnonzero(np.diff(np.r_[False, state, False])).reshape(-1, 2)
        raster.axhspan(row - .35, row + .35, color="#dce9ec", lw=0)
        intervals = [(a * CLOCK.dt, (b - a) * CLOCK.dt) for a, b in edges]
        raster.broken_barh(intervals, (row - .35, .7), facecolor=TEAL, lw=0)
    raster.axvline(1, color=ORANGE, ls="--", lw=1.5)
    raster.set_yticks(range(len(STEPS)), [f"{s:g}" for s in STEPS])
    raster.set(xlim=(0, end), xlabel="Time (s)", ylabel="Step ΔS")
    raster.set_xticks(np.arange(0, 21, 2))
    raster.grid(False)
    signal.legend(handles=[Patch(color=TEAL, label="CW · tumble"),
                           Patch(color="#dce9ec", label="CCW · run")],
                  loc="lower right", bbox_to_anchor=(1, 1.005), ncol=2, frameon=False, fontsize=9)
    panel(response, "B    First run")
    response.plot(STEPS, runs, marker="o", color=TEAL, lw=2, ms=5)
    response.set(xticks=STEPS, xlabel="Step ΔS", ylabel="Duration (s)", ylim=(.4, 1.55))


def draw_population(fig, grid, field, result, row):
    """Compare held-out histograms and moments with the independent fit."""
    time, stats = result["time"], result["stats"]
    letters = "CDE" if field == "Slab" else "FGH"
    # Center the middle display bin on the point start. Fit on the full 1 µm grid.
    bins = EDGES[::BIN_WIDTH]
    for j, t in enumerate(SNAPSHOTS):
        ax = fig.add_subplot(grid[row, j])
        panel(ax, f"{letters[0]}{j+1}    {field}  ·  {t} s")
        i = np.searchsorted(time, t)
        observed = result["counts"][j] / N
        fitted = result["mass"][i].reshape(-1, BIN_WIDTH).sum(axis=1)
        ax.stairs(observed, bins, fill=True, color=TEAL, alpha=.55)
        ax.stairs(fitted, bins, color=ORANGE, lw=1.7)
        ax.set(xlim=(0, LENGTH), xticks=np.linspace(0, LENGTH, 5), xlabel="Position (µm)",
               ylim=(0, 1.06 if t == 0 else .42))
        if j == 0:
            ax.set_ylabel(f"Fraction / {BIN_WIDTH} µm")

    mean = fig.add_subplot(grid[row + 1, :2])
    spread = fig.add_subplot(grid[row + 1, 2:])
    panel(mean, f"{letters[1]}    {field} mean displacement")
    panel(spread, f"{letters[2]}    {field} position variance")
    mean.axhline(0, color="#8097a4", lw=.9, ls="--")
    delta, halfwidth = result["displacement"], result["halfwidth"]
    mean.fill_between(time, delta - halfwidth, delta + halfwidth, color=TEAL, alpha=.12, lw=0)
    upper = max(25, 1.12 * (delta + halfwidth).max(), 1.12 * (result["mean"] - START).max())
    mean.set(ylabel=f"Mean x − {START:g} (µm)", ylim=(-10, upper))
    spread.set(ylabel="Variance (µm²)", ylim=(-200, 8500))
    for ax, raw, predicted, label in [
        (mean, delta, result["mean"] - START, f"v = {stats['v_um_s']:.3f} µm/s"),
        (spread, result["variance"], result["var"], f"D = {stats['D_um2_s']:.1f} µm²/s"),
    ]:
        ax.scatter(time, raw, s=10, color=TEAL, alpha=.85)
        ax.plot(time, predicted, lw=1.8, color=ORANGE)
        ax.set(xlim=(-1, 101), xlabel="Time (s)")
        ax.text(.03, .93, label, transform=ax.transAxes, va="top", color=INK, fontsize=10)


def plot_mechanism(name, trial, slab, slope):
    fig = plt.figure(figsize=(12, 14.2), layout="constrained")
    grid = fig.add_gridspec(5, 4, height_ratios=[1.45, .85, 1, .85, 1])
    fig.suptitle(f"{name}    |    Motor timing and uphill motion at {MOTION.speed_um_per_s:g} µm/s",
                 color=INK, weight="bold", fontsize=16)
    draw_motor(fig, grid, trial)
    draw_population(fig, grid, "Slab", slab, 1)
    draw_population(fig, grid, "Slope", slope, 3)
    fig.supxlabel(f"C–H     Teal = {N:,} agents (seed 1)     •     Band = pointwise 95% CI for mean     •     Orange = fit (seed 0)",
                  color=INK, fontsize=10)
    plot_path.mkdir(exist_ok=True)
    fig.savefig(plot_path / f"{name}_mechanism.png", dpi=160)
    return fig


def population_trials(field, *, simulate=False):
    """Fill missing summaries, or refit every controller when simulate=True."""
    for name in CONTROLLERS:
        if simulate or not (SUMMARY_DIR / f"{name}_{field}.npz").is_file():
            simulate_population(name, field)
    return {name: load_population(name, field) for name in CONTROLLERS}


def print_fits(results):
    """Summarize the fit and held-out displacement at the final time."""
    print("Model   v (µm/s)   D (µm²/s)    W₁ / W₁₀ (µm)     Δx and 95% CI (µm)")
    for name, result in results.items():
        s = result["stats"]
        d, h = result["displacement"][-1], result["halfwidth"][-1]
        print(f"{name}    {s['v_um_s']:7.3f}     {s['D_um2_s']:7.1f}       "
              f"{s['W1_um']:5.2f} / {s['W1_zero_um']:5.2f}      {d:5.1f} [{d-h:.1f}, {d+h:.1f}]")
    print(f"\nWall counts for seeds 0 and 1 ({N:,} agents per seed)")
    for name, result in results.items():
        s = result["stats"]
        print(f"{name}    agents {s['wall_agents']}    visits {s['wall_contacts']}")


if __name__ == "__main__":
    steps = {name: motor_trial(name) for name in CONTROLLERS}
    slab = population_trials("Slab", simulate=True)
    slope = population_trials("Slope", simulate=True)
    for name in CONTROLLERS:
        plot_mechanism(name, steps[name], slab[name], slope[name])
    plt.show()
