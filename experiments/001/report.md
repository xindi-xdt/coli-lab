# Report 001
Experiment on FixedLIF and FN.
This is a behavior report, to show things work. Therefore there is little analysis.

However, note the bullet points, might be useful for analysis.

Experiments
```text
phase
Single
- Analysis: phase, input-frequency, input-duty cycle 
- Chemotaxis
Population
- CW bias
- Impulse response, step response

```

## Chemotaxis
60 seconds, dish size=200

### LIF neuron
![chemo_lif_plot=signals.png](artifacts/chemo_lif_plot%3Dsignals.png)
![chemo_lif_plot=trajectory.png](artifacts/chemo_lif_plot%3Dtrajectory.png)

### FN neuron
![chemo_fn_plot=trajectory.png](artifacts/chemo_fn_plot%3Dtrajectory.png)
![chemo_fn_plot=signals.png](artifacts/chemo_fn_plot%3Dsignals.png)

![freq_input_fn_plot=frequency.png](artifacts/freq_input_fn_plot%3Dfrequency.png)
![freq_input_fn_plot=motor_output.png](artifacts/freq_input_fn_plot%3Dmotor_output.png)

## Population behavior
### 1. Add noise to splash it apart
- Turning bias is not the same for LIF and FN. 
- Input range needs to be checked.
- Behavior scatters after 5s, Wait for 10 s to add signal.

LIF:
![bcw_lif.png](artifacts/bcw_lif.png)
FN:
![bcw_fn.png](artifacts/bcw_fn.png)
### 2. Response
FN:
![pop_fn_response=pulse.png](artifacts/pop_fn_response%3Dpulse.png)
![pop_fn_response=step.png](artifacts/pop_fn_response%3Dstep.png)

LIF:
![pop_lif_response=pulse.png](artifacts/pop_lif_response%3Dpulse.png)
![pop_lif_response=step.png](artifacts/pop_lif_response%3Dstep.png)

## Phase plot for FN
![phase_ic=0.5.png](artifacts/phase_ic%3D0.5.png)
![phase_ic=1.png](artifacts/phase_ic%3D1.png)