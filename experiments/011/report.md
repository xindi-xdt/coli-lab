# 011 · Mean chemotactic drift follows the log gradient

Across 13 simulated conditions, Bacteria with the tuned LIF motor moved uphill
on average in every nonflat field. Gradient descent (GD) on −ln S predicted
the population's mean displacement well. Individual positions remained widely
dispersed, and the motor emitted about one spike per second.

![Comparison of mean drift, concentration, scale sensitivity and motor events](artifacts/benchmark.png)

**Figure 1.** A shows the signed ramp responses, including the two calibration
slopes at ±0.004 µm⁻¹. B and C track the same population from the left side
of the Gaussian. D rescales the entire field. E fixes the initial absolute
slope while varying the log slope. Lines in A, D and E connect the tested
conditions. Error bars and shading give approximate pointwise 95% Monte Carlo
intervals across agents. F averages the share of 50 ms bins with spikes or
GD evaluations and the fraction of time spent tumbling across conditions.

## 1. Where the GD approximation works

We simulated 16,384 agents per condition for 20 s. We fitted one learning
rate on opposite exponential ramps at unit starting concentration. The
estimate was 84.74 µm²/s for log GD (SE 3.73). We used the same numerical
rate for raw GD, matching the two initial speeds at S = 1. No held-out
condition contributed to the fit. The [design](design.md) gives the full
protocol and criteria.

| Held-out conditions | GD on −S, RMSE (µm) | GD on −ln S, RMSE (µm) | Relative error, raw / log |
| --- | ---: | ---: | ---: |
| Four signed ramps and flat control | 1.11 | 0.64 | 13.4% / 7.8% |
| Two Gaussian starts | 5.79 | 0.62 | 46.6% / 5.0% |
| Four concentration and slope controls | 11.84 | 0.65 | 150.6% / 8.3% |

Errors compare predicted and measured mean x displacement at 20 s. Relative
error divides RMSE by the RMS of the measured means in each group. Predictions
are conditional on the fitted rate. Only log GD met the 30% criterion on both
ramps and Gaussian starts. Flat-field displacement was −0.08 µm (95% interval
−0.92 to 0.75). Every transverse mean was within 1.1 SE of zero.

**The centroid and individual performance tell different stories.** Starting
180 µm left of the Gaussian peak, mean displacement was 12.52 µm toward the
peak, close to the 13.06 µm log-GD prediction. The standard deviation of
individual x positions was 52.31 µm. Mean S rose from 0.487 to 0.512, close
to raw GD (0.513) and below log GD (0.538). On a curved field, concentration
at the mean position can differ from the mean concentration. This experiment
does not establish convergence of individual agents.

## 2. Relative gradients predict drift

At fixed log slope 0.004 µm⁻¹, raising starting S from 0.25 to 4 changed mean
displacement from 6.56 to 6.46 µm. The difference was −0.10 µm (95% interval
−1.27 to 1.07). Raw GD predicted a change from 1.70 to 28.70 µm. In a separate
matched-seed test, the 16-fold rescaling preserved sampled position statistics
and motor counts. Scaling S and the adapted K together preserves the controller
input ratio S/K.

At the same initial absolute slope 0.004, reducing starting S from 2 to 0.5
quadrupled the log slope. Mean displacement increased from 3.18 to 12.34 µm,
a difference of 9.16 µm (95% interval 7.99 to 10.33). The two controls together
support sensitivity to ∇S/S over the tested range.

## 3. Sparse signaling at the motor

Spikes occupied 5.22–5.25% of 50 ms bins across conditions, below the 10%
criterion. Each agent averaged 1.044–1.050 spikes/s. Each counted spike
initiated a tumble here, and CW persisted for 12.00–12.07% of the time.
GD evaluated its gradient 200 times/s, covering every bin. Both simulations
still updated state every 5 ms. Sparse motor output alone gives no estimate
of computational or energy savings.

## Numerical checks and reproduction

Halving the step to 2.5 ms with 4,096 independent agents changed mean
displacement by +0.43 µm on the flat field, +1.16 µm on the steep positive
ramp and +0.49 µm at the left Gaussian start. Each difference was within
1.22 combined SE. Spike rates changed by less than 0.003 Hz. CW duration
was more sensitive to discretization, rising by about 0.3 percentage points.

From the repository root in the project environment, use
`python -m unittest discover -s experiments/011` for the checks and
`python experiments/011/run.py` to regenerate the [paths](data/paths.csv),
[endpoints](data/endpoints.csv), [errors](data/errors.csv),
[step-size check](data/refinement.csv) and figure. The [notebook](run.ipynb)
reads the saved outputs without simulating again.
