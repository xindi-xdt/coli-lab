# 011 · Does Bacteria + LIF follow a gradient?

Test the closed-loop controller from 010. The input is the local concentration
at the agent's current position. The motor determines when to stop and reorient.
Only gradient descent (GD) sees a spatial derivative.

## Protocol

- Use the 010 controller (c = 1, n = 6, set point 0.5) and tuned LIF
  (k₁ = 1.85, k₂ = 25, resting voltage 0.33, reset −2, threshold 0,
  CW threshold 0.05). Swim at 20 µm/s with uniform turns at CW onset.
- Run 16,384 agents per condition for 20 s at 5 ms resolution. Initialize K
  at local equilibrium, draw independent uniform headings and phases from a
  settled LIF cycle, and retain the initial CW state. Use distinct seeds
  starting at 11000. A 600 µm radius keeps even a straight 400 µm swim
  from the most distant start (180 µm) inside the dish.
- Use analytic GD with the same start, clock and duration. Compare descent
  on −S and on −ln S. Their displacements per step are η Δt ∇S and
  η Δt ∇S/S. Match their local speed at S = 1, the reference concentration.
  Fit η once from the difference in mean x velocities on two calibration
  ramps, divided by the difference in log slopes. A nonpositive estimate
  fails the uphill test. Never refit to a new scale or peak.

## Tests and interpretation

1. **Mean drift.** On S = B exp(gx), start at (0, 0) with B = 1. Calibrate
   at g = ±0.004 µm⁻¹. Hold out 0, ±0.002 and ±0.008 µm⁻¹. Also start at
   (±180, 0) on S = exp(−(x² + y²)/(2 × 150²)). The Gaussian log gradient
   weakens toward the origin. Check signs, flat and transverse drift, and
   compare the predicted and observed mean x displacements. Call the
   approximation useful if both held-out ramp and peak endpoint RMSEs
   are below 30% of the corresponding observed RMS displacements and all
   nonflat means point uphill. Report individual spread and mean S too.
   A moving centroid does not imply individual convergence.
2. **Log sensitivity.** Hold g = 0.004 and change B across 0.25, 1, 4.
   Separately hold the initial absolute slope Bg = 0.004 with
   (B, g) = (0.5, 0.008), (1, 0.004), (2, 0.002). Only the central point
   was used in calibration. Raw gradients subsequently vary along the
   path. Compare both GD predictions on the four new conditions. Look for
   lower log-GD endpoint RMSE, little scale dependence at fixed g and
   decreasing drift at fixed initial Bg. Report uncertainty on contrasts.
3. **Sparse motor output.** Count pre-reset threshold events, transitions
   into CW, and CW duration separately. Measure the fraction of fixed
   50 ms bins containing at least one spike per agent. Define sparse as
   under 10% occupied bins in every condition, with measurable uphill drift.
   Report spikes/s and compare to GD gradient calls at every integration
   step, including zero gradients. Both algorithms update internal state
   every step. These counts cannot establish energy or compute savings.

Report means with approximate 95% Monte Carlo intervals from independent
agents (mean ± 1.96 SE). GD predictions are conditional on the fitted η.
Use the flat field as a negative control. Report deviations and failed tests.
