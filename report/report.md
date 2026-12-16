# Can a single adaptive spiking neuron guide an uphill search?

## Abstract

We tested whether a single adaptive integrate-and-fire (AIF) neuron could guide a moving point toward
higher values of a scalar objective. The neuron sampled the objective at its current position and
triggered random turns. On a linear ramp, reversing the slope reversed the direction of mean motion.
On a concave quadratic, the mean position moved toward the maximum, but the mean objective fell as
trajectories spread. On a flat field separating two peaks, gradient descent on the negative objective
stopped wherever the gradient vanished. The AIF search could cross the flat region. Slowing
adaptation decay eightfold raised the probability of leaving the lower peak within 10 s from
14.5% to 63.2%. In separate trials starting at the higher maximum, mean time to first exit fell
from 10.54 to 5.43 s. The same change that helped the searcher escape also made it harder to stay
near the better solution.

## Introduction

A searcher that senses only the scalar value $S$ at its current location has no direct information
about which way to turn. One solution, inspired by the run-and-tumble motion of *Escherichia coli*,
is to change how long the searcher travels in its current direction. Even uniformly random turns
can produce uphill drift if runs last longer in favorable directions.

[Nicolau et al. (2008)](https://doi.org/10.1016/j.biosystems.2008.05.009) used temporal comparisons
in a run-and-tumble optimization algorithm. [Kishore et al. (2021)](https://arxiv.org/abs/2105.01358)
implemented navigation from a single concentration sensor with a network of spiking neurons.
Here we ask how much of this behavior one adaptive spiking unit can produce when an external
movement rule supplies speed and random headings. We compare it with an optimizer that has access
to the exact spatial gradient. We first test how slope and curvature affect motion, then ask whether
the same firing dynamics favor both finding a better peak and remaining near it.

## Methods

### Objective and controllers

The search space was a disk of radius 100 µm. The objective was to maximize dimensionless attractant
$S(\mathbf r)$ at position $\mathbf r=(x,y)$. Equivalently, the loss was $L=-S$. All simulations
used attractant fields. A repellent objective would reverse the preferred direction.

**Single-neuron search.** We used a leaky integrate-and-fire neuron with spike-triggered adaptation
([Gerstner et al., 2014, §6.1](https://neuronaldynamics.epfl.ch/online/Ch6.S1.html)).
Between spikes, voltage $V$ and the inhibitory adaptation current $w$ followed

$$
\tau_m \dot V = -V + I_b + k[1-2S(\mathbf r)] - w,
\qquad
\dot w = -b f_{\mathrm{target}} w .
$$

We used $\tau_m=0.2$ s, $I_b=1.334271451$, $k=0.164832720$ and $b=0.08$.
An increase in $S$ reduces the drive to threshold. A spike at $V\geq 1$ resets $V$ to zero
and adds $b$ to $w$, delaying the next spike. There is no separate refractory timer.
On a step without a spike, the searcher moves at speed $v$ along its heading. On a spike step
it stays in place and chooses a new heading by adding an angle drawn uniformly from $[-\pi,\pi)$.
This switch lets a change in spike timing alter run length. The neuron controls when to turn.
The movement rule stores the position and heading and supplies the random angle.

The parameter $f_{\mathrm{target}}$ sets the decay time $1/(b f_{\mathrm{target}})$.
Summing the updates to $w$ over a duration $T$ with $N_T$ spikes gives

$$
\frac{N_T}{T}
= f_{\mathrm{target}}\overline w +
\frac{w(T)-w(0)}{bT},
$$

where $\overline w$ averages the pre-update values. Even after the transient, the mean rate
depends on $\overline w$, which can vary with the stimulus. We therefore measured the firing rate
under each constant starting stimulus.

**Gradient descent.** The comparison used the analytic gradient of $S$ to descend $L$,

$$
\mathbf r_{n+1}=\Pi_R\left(\mathbf r_n+\eta h\nabla S(\mathbf r_n)\right).
$$

Here $h$ is the time step, $\eta$ is a mobility in µm²/s, and $\Pi_R$ projects points outside
the disk radially onto its rim. We applied the same projection after AIF movement. The gradient
step size is $\eta h$ and the speed before projection is $\eta\lVert\nabla S\rVert$.
We compared both methods over equal simulated time. They have different information requirements
and travel distances.

### Landscapes

For the smooth fields we varied only $x$ so that the gradient and curvature could be controlled
independently. The coordinate $y$ remained free. We used

$$
S(x,y)=0.5+gx-\tfrac12\kappa x^2.
$$

For the linear fields, $\kappa=0$ and $g$ was $-0.004$, $0$, $0.002$ or $0.004$ µm⁻¹.
For the quadratics, $g=0$ and $\kappa$ was $4\times10^{-5}$ or $8\times10^{-5}$ µm⁻².
The maximizing set for either quadratic is the line $x=0$.

For the **spike-and-slab field** we placed a narrow, high peak and a broader, lower peak on an
exactly flat background. With $[z]_+=\max(z,0)$ and $d_j$ the distance to center $j$, the field was

$$
S(\mathbf r)=0.1+\sum_{j=1}^2 (H_j-0.1)
\left[1-\frac{d_j^2}{a_j^2}\right]_+^2 .
$$

| Peak | Center (µm) | Radius $a_j$ (µm) | Height $H_j$ |
| --- | ---: | ---: | ---: |
| Local | (−40, 0) | 34 | 0.55 |
| Global | (40, 0) | 18 | 1.00 |

The supports are disjoint. Each peak joins the slab with zero slope. Thus the slab gives an exact
test of what happens when the gradient supplies no direction.

### Simulation

We used forward Euler steps of $h=0.01$ s. Before movement, we initialized $V=w=0$ and held
the input fixed at the starting $S$ for 150 s. We counted spikes over the next 100 s. Each AIF
trial drew a state uniformly from that interval and an independent uniform heading. This avoided
synchronizing the first turn across trials. Trials shared no information. The deterministic gradient
method required one trajectory per starting point and mobility, with $\eta=500$ or $1000$ µm²/s.

- **Smooth fields.** We ran 16,384 AIF trials per field and speed for 12 s, using $v=5$ or
  $10$ µm/s and $f_{\mathrm{target}}=4$ s⁻¹. All trajectories began at $(0,0)$ on the ramps
  and $(-35,0)$ µm on the quadratics. Every 0.25 s we recorded the mean and variance of $x$
  and the mean of $S$. We checked each recorded gradient position against the discrete solution.
- **Two peaks.** We ran 2,048 AIF trials per starting point and parameter setting for 60 s at
  $v=10$ µm/s. We varied $f_{\mathrm{target}}$ over $0.5,1,2,4,8$ s⁻¹. A control with $k=0$
  and $f_{\mathrm{target}}=4$ s⁻¹ turned without sensing $S$. We started separate groups at each
  peak center and on the slab at the disk center $(0,0)$. We also started gradient trajectories at
  $(-25,0)$ and $(48,0)$ µm to test motion on the peak slopes.

We scored **escape** as the first exit from the local peak's 34 µm radius within 10 s.
**Discovery** required entering the global peak's inner 9 µm within 60 s. Throughout this core,
$S>0.60625$, above the local maximum. **Residence** was the time from a start at the global
maximum until the first exit from its full 18 µm radius, capped at 60 s. We also measured the
fraction of all post-step samples in the core, including returns. We evaluated these events at
every integration step. Error bars and reported margins show pointwise Monte Carlo uncertainty
($\pm 1.96$ standard errors across independent trials). They omit uncertainty in fitted coefficients.

## Derivation

### From spike timing to spatial drift

Consider one run after a reset in direction $\mathbf u$. For a weak, locally constant gradient,
the signal change after elapsed time $s$ is approximately $vs\,\mathbf u^\top\nabla S$.
Compare two runs with identical initial $w$ and voltage. Until the first spike, their adaptation
currents follow the same decay. Integrating the resulting change in voltage relative to a flat
field with the same starting value gives the following perturbation of the subthreshold
voltage at the unperturbed crossing time $T_0$,

$$
\delta V(T_0) \simeq
-2kv\,\mathbf u^\top\nabla S
\left[T_0-\tau_m(1-e^{-T_0/\tau_m})\right].
$$

For a crossing with $q=\dot V(T_0^-)>0$, the first-order time shift is
$\delta T\simeq-\delta V(T_0)/q$. An uphill run thus lasts longer. Since uniform headings in
two dimensions have $\mathbb E[\mathbf u\mathbf u^\top]=I/2$, averaging $v\mathbf u\,\delta T$
and dividing by $T_0$ gives a local approximation to the drift,

$$
\frac{\mathbb E[v\mathbf u\,\delta T]}{T_0}
\simeq \chi_{\mathrm{run}}\nabla S,
\qquad
\chi_{\mathrm{run}}=\frac{k v^2}{q T_0}
\left[T_0-\tau_m(1-e^{-T_0/\tau_m})\right].
$$

This calculation predicts a quadratic dependence on speed at fixed crossing time and slope
$q$. It omits discretization and changes in the distribution of $w$ between runs. We therefore
estimated the effective mobility $\chi$ over many runs.

On a flat field with a regular interspike interval $T_0$, a completed run covers
$\ell=v(T_0-h)$ because one step is spent turning. Independent headings give an axial variance
of $\ell^2/2$ per run. Matching its growth to $2Dt$ gives $D\simeq v^2(T_0-h)^2/(4T_0)$.
This predicts a fourfold increase in the rate of variance growth when speed doubles.

### Position density and the gradient benchmark

Following the velocity-jump framework of [Othmer et al. (1988)](https://doi.org/10.1007/BF00277392)
and the weak-bias diffusion analysis of [Othmer and Hillen (2002)](https://doi.org/10.1137/S0036139900382772),
we approximate the flux of position density $p$ over many runs by
$\mathbf J=\chi p\nabla S-D\nabla p$. With constant $\chi$ and $D$, conservation of probability gives

$$
\partial_t p=-\nabla\cdot\mathbf J
=D\Delta p-\chi\left(\nabla S\cdot\nabla p+p\,\operatorname{tr}H_S\right),
\qquad H_S=\nabla^2 S .
$$

The gradient sets the drift direction. The Hessian enters through the divergence of the drift,
so negative curvature can concentrate the density. We test this approximation in the interior
of the disk. The threshold process retains memory, and projection at the wall can accumulate
probability on the rim.

For the gradient method, the interior continuous-time limit gives
$\dot{\mathbf r}=\eta\nabla S$ and $\ddot{\mathbf r}=\eta^2 H_S\nabla S$.
Its density follows the same transport equation with $\chi=\eta$ and $D=0$.
An initially fixed position remains a point mass.

### Linear and quadratic predictions

For a point start at $x_0$, integrating the density equation over an unbounded domain yields
$\dot m=\chi(g-\kappa m)$ and $\dot A=2D-2\chi\kappa A$, where $m=\mathbb E[x]$
and $A=\operatorname{Var}(x)$. For $D>0$ and $t>0$ the predicted marginal density is

$$
p_x(x,t)=\frac{1}{\sqrt{2\pi A(t)}}\exp\left[-\frac{(x-m(t))^2}{2A(t)}\right].
$$

Solving the moment equations and iterating the gradient update gives the following predictions
at $t=nh$.

| Field | AIF mean $m(t)$ | AIF variance $A(t)$ | Exact gradient iterate before projection |
| --- | --- | --- | --- |
| Linear | $x_0+\chi gt$ | $2Dt$ | $x_0+n\eta h g$ |
| Quadratic | $x_0e^{-\chi\kappa t}$ | $\frac{D}{\chi\kappa}(1-e^{-2\chi\kappa t})$ | $x_0(1-\eta h\kappa)^n$ |

The quadratic gradient iteration contracts for $0<\eta h\kappa<2$. For AIF, even when the
mean moves toward zero, the expected objective depends on both moments,

$$
\mathbb E[S]=0.5-\frac{\kappa}{2}\left(m^2+A\right).
$$

The mean score therefore improves only if the decrease in $m^2$ exceeds the
increase in variance.

For each speed we estimated $D$ from $A(T)/(2T)$ on the flat field and $\chi$ from
$[m_{+g}(T)-m_{-g}(T)]/(2gT)$ at $g=0.004$ µm⁻¹ and $T=12$ s. We used those coefficients
unchanged for the weaker ramp and both quadratics.

## Results

### Single neuron demo



### Reversing the slope reversed the drift

For AIF at 10 µm/s, mean displacement along $x$ after 12 s was $+2.49$ µm on the steep positive ramp and
$-2.49$ µm on the negative ramp of equal steepness (Figure 1A). The corresponding flat-field
estimate was $+0.26\pm0.32$ µm. The fitted mobility $\chi$ increased from 13.5 to 51.8 µm²/s
when speed doubled from 5 to 10 µm/s. On the weaker ramp, the model predicted displacements
of 0.32 and 1.24 µm. The observed values were $0.32\pm0.16$ and $1.07\pm0.32$ µm, respectively.

Doubling the AIF running speed increased the flat-field diffusion estimate from 4.45 to
17.91 µm²/s, a factor of 4.03 (Figure 1B).
At 10 µm/s on the steep positive ramp, the standard deviation of position was 21.21 µm,
more than eight times the mean displacement. Individual searches were therefore highly variable
despite a clear bias in the ensemble.

For gradient descent (GD), displacement after 12 s was proportional to both the slope $g$ and
the mobility $\eta$ (Figure 1C). On the steep positive ramp, GD traveled 24 µm at
$\eta=500$ µm²/s and 48 µm at $\eta=1000$ µm²/s.

![Mean displacement versus linear slope for both methods and growth of the flat-field AIF variance.](../experiments/008/artifacts/linear.png)

**Figure 1. Search on linear and flat fields.** **A** shows mean AIF displacement along $x$
after 12 s versus slope. **B** shows how the variance of AIF positions along $x$ grows over
time on the flat field. **C** shows gradient descent (GD) displacement after 12 s versus slope
at two mobilities. Points show simulations. Dashed lines show the calibrated drift–diffusion
model in A and B and the exact GD solution $x(t)=\eta gt$ in C. Panels A and C use different
vertical scales.
Error bars in this and subsequent figures show approximate 95% intervals for the indicated
sample estimates.

### On a quadratic, inward drift did not ensure a higher mean score

At 10 µm/s, doubling curvature increased the mean shift toward the maximizing line from
0.71 to 1.44 µm (Figure 2A). For the stronger curvature, the model predicted a final mean
of −33.30 µm and variance of 409.1 µm². We observed $-33.56\pm0.31$ µm and 400.9 µm².
At most 10 of 16,384 trials contacted the wall in any smooth-field condition.

The **mean objective decreased in all four AIF quadratic conditions**. At the higher speed
and curvature, the square of the mean position fell from 1,225 to about 1,126 µm², while the variance
grew from zero to 401 µm² (Figure 2C). The resulting mean score fell from 0.4510 to
$0.4389\pm0.0009$. At the same curvature, gradient descent with $\eta=1000$ µm²/s reached
$x=-13.40$ µm and raised the score to 0.4928. Across the smooth fields, all recorded
gradient positions agreed with the discrete predictions to within $10^{-9}$ µm.

![Quadratic mean positions over time and final AIF position densities compared with theory.](../experiments/008/artifacts/quadratic.png)

**Figure 2. Curvature draws the mean toward the maximum while AIF trajectories disperse.**
A and B show AIF at 10 µm/s and gradient descent at $\eta=1000$ µm²/s, respectively.
Curvatures are in µm⁻². Points are simulations and dashed curves are continuous-time predictions.
C shows the marginal density of $x$ in 5 µm bins for the stronger curvature at 12 s.
Dashed curves give Gaussian predictions using only the linear-field calibration. The vertical
line marks the maximizing coordinate.

### Crossing a plateau and remaining at a peak favored different firing dynamics

At both gradient mobilities, the searcher stayed at the disk center or at the local maximum
when initialized there. Starting on the lower peak's slope at $x=-25$ µm led to the local maximum.
Starting at $x=48$ µm, already within the higher peak's core, led to the global maximum.
The zero gradient on the intervening slab prevented further progress from the disk center.

The AIF search crossed the slab even without a local gradient. Starting at the lower maximum,
reducing $f_{\mathrm{target}}$ from 4 to 0.5 s⁻¹ increased escape by 10 s from 14.5% to
63.2% and discovery by 60 s from 3.8% to 13.6%. Most trajectories still missed the core.
Starting on the slab gave a different pattern. Discovery varied between 26.5% and 29.2%
for settings from 0.5 through 4 s⁻¹ and fell to 17.2% at 8 s⁻¹.

| $f_{\mathrm{target}}$ (s⁻¹) | Exit from local peak by 10 s | Reach core from local peak by 60 s | Reach core from slab by 60 s | First stay from global maximum (s) |
| ---: | ---: | ---: | ---: | ---: |
| 0.5 | 63.2% | 13.6% | 27.4% | 5.43 |
| 1 | 43.2% | 10.4% | 29.2% | 6.23 |
| 2 | 23.9% | 5.0% | 28.6% | 8.10 |
| 4 | 14.5% | 3.8% | 26.5% | 10.54 |
| 8 | 8.3% | 1.1% | 17.2% | 11.06 |
| 4, no sensing | 27.1% | 4.5% | 23.4% | 5.76 |

Separate trials starting at the global maximum showed the cost of easier escape. Reducing
$f_{\mathrm{target}}$ from 4 to 0.5 s⁻¹ shortened mean first residence from 10.54 to 5.43 s.
Including returns, the fraction of time in the core fell from 21.2% to 5.5%. Even at 8 s⁻¹,
where the first stay was longest, the core occupied only 17.7% of the observation time.

![The two-peak profile, escape and discovery fractions, and first residence versus adaptation parameter.](../experiments/008/artifacts/peaks.png)

**Figure 3. Low firing rates facilitate escape and shorten residence.** A shows a cross-section
through the peak centers. Dots mark the three AIF starts and shading marks the width of the global
core on this axis. B distinguishes local exit by 10 s from core entry by 60 s. C shows the mean
time to leave the full high peak when released at its center. The diamond shows the control with
sensory gain set to zero.

At $f_{\mathrm{target}}=4$ s⁻¹ the constant-input firing rates were 1.71 Hz on the slab,
1.28 Hz at the local maximum and 0.77 Hz at the global maximum. At 0.5 s⁻¹ these rates fell
to 0.25, 0.17 and 0.10 Hz, respectively. Adaptation therefore left a measurable dependence
of the firing rate on the constant stimulus.

With sensing disabled at $f_{\mathrm{target}}=4$ s⁻¹, the rate was 1.33 Hz everywhere.
The control found the core from the slab in 23.4% of trials and from the local maximum in
4.5%. With sensing, these fractions were 26.5% and 3.8%, respectively. The clearest difference
was in first residence at the higher peak, which rose from 5.76 s without sensing to 10.54 s
with sensing.

## Discussion

One adaptive neuron can bias a search uphill when coupled to a random turning rule. The distinction
between mean motion and optimization matters most near a maximum. On a linear field, a change in
mean position determines the change in mean objective exactly. On a concave quadratic, dispersion
also contributes. In these simulations it outweighed the gain from inward motion.

The two-peak field illustrates why the choice of endpoint matters. From the local maximum,
the lowest tested $f_{\mathrm{target}}$ gave the highest probability of discovering the global
core, but the largest mean final score occurred at 2 s⁻¹ (0.226, versus 0.139 at 0.5 s⁻¹).
The searcher has no rule to stop at a good location or recover the best one visited. An application
that returns the best value encountered could therefore rank these settings differently from one
that returns the final position.

Three limits qualify this interpretation. First, residence was measured after starting at the
global maximum. A searcher arriving from the slab can enter with a different heading and adaptation
state. Second, setting $k=0$ changes the baseline firing rate as well as removing sensory information.
A rate-matched control would help isolate the role of stimulus history. Third, the drift–diffusion
approximation uses coefficients estimated over 12 s on smooth fields. Sharp changes in slope,
long runs and repeated wall contacts can invalidate that approximation. The two-peak results are
direct simulations. They provide evidence for a finite-time tradeoff under the tested geometry
and do not establish convergence to a global optimum.

## Reproducibility

[Experiment 008](../experiments/008/run.py) specifies the fields, trial counts and random seeds.
From the repository root, run `python experiments/008/run.py` in the project environment.
The script uses the [search utilities](../utils/search.py) and [landscapes](../utils/environment.py)
to regenerate the figures and four tables of [spatial moments](../experiments/008/data/smooth.csv),
[endpoint densities](../experiments/008/data/density.csv), [peak outcomes](../experiments/008/data/peaks.csv)
and [gradient endpoints](../experiments/008/data/gradient.csv).
The [notebook](../experiments/008/run.ipynb) displays the saved results without rerunning simulations.

## References

- Gerstner, W., Kistler, W. M., Naud, R., & Paninski, L. (2014).
  [Neuronal Dynamics, §6.1](https://neuronaldynamics.epfl.ch/online/Ch6.S1.html). Cambridge University Press.
- Kishore, A., Saraswat, V., & Ganguly, U. (2021).
  [Simplified klinokinesis using spiking neural networks for resource-constrained navigation on the neuromorphic processor Loihi](https://arxiv.org/abs/2105.01358).
  arXiv:2105.01358.
- Nicolau, D. V. Jr., Burrage, K., Nicolau, D. V., & Maini, P. K. (2008).
  [‘Extremotaxis’ — Computing with a bacterial-inspired algorithm](https://doi.org/10.1016/j.biosystems.2008.05.009).
  *BioSystems*, 94, 47–54.
- Othmer, H. G., Dunbar, S. R., & Alt, W. (1988).
  [Models of dispersal in biological systems](https://doi.org/10.1007/BF00277392).
  *Journal of Mathematical Biology*, 26, 263–298.
- Othmer, H. G., & Hillen, T. (2002).
  [The diffusion limit of transport equations II. Chemotaxis equations](https://doi.org/10.1137/S0036139900382772).
  *SIAM Journal on Applied Mathematics*, 62, 1222–1250.
