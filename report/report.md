Research question: single unit nonlinear adaptive control for optimization

Proposal: An adaptive integrate-fire neuron can perform gradient descent (optimization) for a single variable S (stimulant). The mechanism
is borrowed from bacteria E. coli. Specifically, the neuron senses S and uses it as the I_ext. S increase reduces firing
rate, and S decrease increases firing rate. The neuron turns as it fires, other times, it runs. Adaptation happens when
S(t) is uniform, then neuron returns to internal firing rate.

The purpose of this paper is to present the perspective that optimization is possible with a single neuron.
Justifications and analysis will be made around it.



## Introduction

[//]: # (Have people done it? )

[//]: # (What is the justification for switch and refractory?)

## Methods

[//]: # (1. bacteria + motor. Bacteria is integral controller.)

[//]: # ()
[//]: # (1.1 Motor is LIF.)

[//]: # ()
[//]: # (1.2 Motor is FN.)

[//]: # ()
[//]: # (1.3 Motor is a stochastic process)

1. AIF neuron
2. Gradient descent

Landscapes

- Linear
- Quadratic
- Spike-and-slab (to be created in utils/environment.py)

## Derivation
Use 

## Results

The context that it works

The context that it doesn't

The mathematical framework to bound its working range.

Limitations of a single unit.

## Discussion