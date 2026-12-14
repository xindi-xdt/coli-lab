4/12/2026 _Drosophila_ navigation

Why?

- Optimization problem
- See if it's better/different from bacteria

How?

- Is chemotaxis better performed?
- Does it relate to bacteria strategy?
    - Focus on information pooling
- How does the neural mechanism explain it?
    - Is it done?
    - What remains?

What is the problem

- Optimization
- Navigation
    - Spatial navigation
- Memory (integration)
- Egocentric (idiothetic) // allocentric

# Olfactory navigation

Case: A vector-based strategy for olfactory navigation in Drosophila: fruit fly facing odor plume, senses at rim, has
memory
of direction (not purely reflex). But doesn't do gradient ascent?

## Compare to bacteria

### Better: memory of direction

Fruit fly has a direction, at least relative. It's not completely stochastic.

How is direction stored:

- EB (ellipsoid body): fly's current heading
- FB (fan-shaped body): desired heading
- PFL3: compares EB FB, steer

Two things: direction, and memory

### Different: edge sensing

Fruit fly performs edge sensing. Boundary has steep gradient.

### Similar: sense gradient

Gradient used to jump in and out of the odor.

# Idiopathic navigation

Case: Idiothetic Path Integration in the Fruit Fly Drosophila melanogaster: local search is done via idiothetic path
integration, not odor nor visual cues. But (1) idiothetic path integration是排除法得到的 (2) just behavior, no neural
data.

## Compare to bac

### Random search before food, find food -> remember -> search with a target

Turn caused by integrator (discussion hypo)
Local search is common: homing, nest provision (desert ant)
Memory ≈ integration

#

## Drosophila anatomy
### Central complex
![fly-brain.png](assets/fly-brain.png)
Protocerebral bridge (PB)
- EPG (external postganglial): compass/heading neurons
  - Connects to PFL3 via direct and indirect (local $\triangle$7 neurons) connections

Fan-shaped body (FB)
- FC2 (fan-shaped body-Crepine type 2): goal neurons (body change, it remains, identified in Maimon lab)
  - In FC2, active cells inhibit less active cells
  - Thus, one bump of activity
  - Thus, one goal.

Ellipsoid body (EB)

Lateral accessory lobe (LAL)
- Output to ventral nerve cord.


Junction: PB @ FB @ LAL
- PFL3 (PB-FB-LAL type 3 neuron): Receive PB, FB output to LAL.



## Papers
2026:

- A vector-based strategy for olfactory navigation in Drosophila: fruit fly facing odor plume, senses at rim, has memory
  of direction (not purely reflex). But doesn't do gradient ascent?

2023:

- Converting an allocentric goal into an egocentric steering signal:

2017:

- Idiothetic Path Integration in the Fruit Fly Drosophila melanogaster: local search is done via idiothetic path
  integration, not odor n visual cues. But (1) idiothetic path integration是排除法得到的 (2) just behavior, no neural
  data.

Terms

- Idiothetic: cue to move comes from the body.
    - Allothetic: cue to move comes from the environment.
- Egocentric:
    - Allocentric:
- Menotaxis: an animal maintains a constant angle relative to an external reference, such as the wind direction or the
  sun.

Labs

- Gaby Maimon, Rockfeller University
    - Drosophila
    - Memory
    - Vector math
- 


