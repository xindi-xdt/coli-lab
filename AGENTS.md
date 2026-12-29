# Agent guide router

## Introduction to this project

Create reuseable methods in utils/ for the experiments, and tell the user.

Project assesses the properties of a bacteria-inspired optimizer. The bacteria optimizer looks for the location with the
highest attractant S (or lowest repellent). It solves a gradient ascent problem for attractant, and descent for
repellent.

report/report.md is in paper style. Agent will write and critique the paper. The goal is to have a first draft of the
methods and results section.

Folder utils/ contains most reusable functions and should be called by experiments/<num>/run.py

- optimizer.py, class AdaptiveIntegrateFire performs bacteria-inspired optimization, and class GradientDescent is a
  comparison. Class Bacteria is classical chemotaxis control (not priority)

If AGENTS.md section "Repository structure" out of date with project, update and tell user.


## Design experiments
- In run.ipynb, run.py
- Read the first markdown block. For each condition, create three blocks: (1) .md design experiment to test the hypothesis. List: independent variable, dependent variable, conditions, metrics, hypothesis. (2) code to generate the plots. (3) .md key observations, whether observation matches hypothesis, why (bug in code, parameter out of range, mechanism). 
- Pay attention to notes under "AGENTS" for further instructions.
- Keep in mind: phenomenon, mechanism, condition. Phenomenon: what is observed. Mechanism: why this happens, use math models when possible. Condition: When does it fail, and when does it not. 
- Identify objective for each experiment, identify objective for each plot. Conclude whether objectives are met.


## Command line terms

- Run `python3 experiments/new.py` from the repository root to create the next numbered experiment from
  `experiments/template/`. Pass a number, as in `python3 experiments/new.py 12`, to create `experiments/012/`.
- "Files in 001" means files in experiments/001/, extrapolate to other numbers.

## Terms

- "bacterium", "optimizer", "AIF", "agent" are used interchangeably. All describe utils/optimizer.py.
- "LIF", "FN", "motor" both refer to utils/motor.py classes. This is because the bacteria motor is modeled using conventional neuron models.
- "Neuron" could be used for AIF as an optimizer, or LIF/FN as a motor.
- "Tumble" = "CW", "Run" = "CCW". The bacterium's motor turns clockwise (CW) when tumbling, and turns CCW when running.

## How to write code

In-line TODO: concise, straightforward code.

Large task from Codex user input: code like you are teaching a college student to maintain their project in a clean,
reusable, and testible manner.

- Code can be easily read.
- While code is correct, reduce complexity.
- Use common abbreviations: fig, ax = plt.subplots

## Repository structure

```text
.
├── .README.md  # Project and experiment guide
├── AGENTS.md
├── experiments/  # Experiment folders in order 001, 002, ...
│   ├── 001/
│   ├── 002/
│   ├── 003/
│   ├── 004/
│   ├── 005/
│   ├── 006/
│   ├── 007/
│   ├── 008/  # Smooth-field and spike-and-slab comparisons for the paper
│   ├── 009/  # Population chemotaxis video and noisy 1D drift–diffusion fits
│   ├── 010/  # Motor responses and controller adaptation
│   │   └── papers/  # Reference papers for this experiment
│   ├── 011/  # Bacteria + LIF drift, log sensitivity and sparse signaling
│   ├── 012/  # Drift–diffusion fits for logarithmic and linear integral controllers
│   ├── 013/  # AIF motor responses, diffusion and uphill drift across baselines
│   ├── new.py  # Create a numbered experiment from the template
│   └── template/
├── mkdocs.yml
├── pixijs/   # PixiJS renderer for experiment videos
├── pyproject.toml
├── report/
│   ├── report-outline.docx  # Paper outline
│   └── report.md  # Paper draft
├── tutorials/  # Tutorial Markdown files and notebooks
│   └── assets/  # Tutorial figures
├── utils/    # Reusable code
│   ├── analysis.py
│   ├── chemotaxis.py  # Steps, ramps, adapted starts, AIF run durations and motor event counts
│   ├── configs.py
│   ├── drift_diffusion.py  # Bounded 1D transport, gain and trajectory recording, fitting
│   ├── environment.py
│   ├── experiments.py
│   ├── graphics.py
│   ├── helper.py
│   ├── interface.py
│   ├── motor.py
│   ├── old-code-dump
│   ├── optimizer.py
│   ├── search.py  # Initial conditions, constant-input response and spatial moments
│   ├── test.py
│   └── video.py  # Render recorded chemotaxis simulations as MP4
└── uv.lock
```

A new experiment uses the next sequential number by default. It starts with the structure in `experiments/template/`.

```text
.
└── 014/
    ├── run.py      # Simulation code
    ├── run.ipynb   # Interactive notebook
    ├── artifacts/  # Generated figures and videos
    └── data/       # Experiment data
```

An experiment can also include `report.md`, a short report using plots from `artifacts/`.

[//]: # (Start with [README.md]&#40;README.md&#41; for the repository overview. This file is a)

[//]: # (router, not a reading list: do not read all linked guides by default. Select)

[//]: # (guides from the requested action, not merely the files or concepts mentioned.)

[//]: # (Each guide is canonical within its scope, not a prerequisite for unrelated work.)

[//]: # ()

[//]: # (Read the selected live guides before performing the matching work. Inspection)

[//]: # (of source code alone does not require a guide unless the inspection itself)

[//]: # (matches a trigger below. Add guides when the task actually crosses into another)

[//]: # (scope; a hypothetical downstream effect is not a trigger. Follow explicit)

[//]: # (cross-references in a loaded guide when they apply to the action at hand.)

[//]: # ()

[//]: # (## Routing table)

[//]: # ()

[//]: # (| Guide | Read when the task involves… | Do not read merely because… |)

[//]: # (| --- | --- | --- |)

[//]: # (| [Experiment Rules]&#40;md/notes/experiment-rules.md&#41; | Designing, creating, changing, or running experiment structures, recipes, compute/analyse/present stages, execution helpers, or scientific input selection; changing experiment discovery, preview, or publication behavior. | You are explaining experiment source code or editing unrelated UI. |)

[//]: # (| [Compute Rules]&#40;md/notes/compute-rules.mdx&#41; | Planning or launching compute, choosing a provider/backend for execution, accessing remote machines, submitting/monitoring jobs, collecting remote outputs, or terminating resources; changing automation that performs these operations. | Source code mentions a backend or an article contains previously collected results. |)

[//]: # (| [Pingstore Rules]&#40;md/notes/pingstore-rules.md&#41; | Reading or writing run artifacts; validating, importing, assembling, transferring, backing up, recovering, or pruning runs; changing storage, provenance, run discovery, asset selection, or run publication behavior. | You are inspecting source code that references run IDs or artifact paths without accessing the artifacts. |)

[//]: # (| [Writing Rules]&#40;md/notes/writing-rules.md&#41; | Creating, editing, or reviewing scientific articles or their supporting figures, captions, references, parameters, or data bindings; changing shared article components or metadata behavior; updating evidence or availability/version tags affected by implementation or run changes. | An implementation change might eventually produce reportable results, but no article work is currently needed. |)

[//]: # (| [Canonical Parameters]&#40;md/notes/canonical-parameters.mdx&#41; | Looking up the reference COBA/PING network and TR01/TR02 training parameters. | You need experiment-specific overrides; the experiment recipe remains authoritative. |)

[//]: # ()

[//]: # (When Writing Rules applies, follow its [Editing and dates]&#40;md/notes/writing-rules.md#editing-and-dates&#41;)

[//]: # (section for substantive saved revisions and incorporated results; preserve)

[//]: # (authored update dates for housekeeping and execution alone. If a code or run)

[//]: # (change actually invalidates existing article evidence or tags, the necessary)

[//]: # (article correction brings Writing Rules into scope; do not defer that correction)

[//]: # (by treating it as hypothetical.)

[//]: # ()

[//]: # (## Routing examples)

[//]: # ()

[//]: # (- Explain an experiment function: inspect its source; no rules guide is required)

[//]: # (  solely because the code belongs to an experiment.)

[//]: # (- Change a recipe: Experiment Rules.)

[//]: # (- Launch that recipe remotely and store its run outputs: Experiment, Compute,)

[//]: # (  and Pingstore Rules.)

[//]: # (- Revise article prose using evidence already supplied: Writing Rules. Add)

[//]: # (  Pingstore Rules if accessing run artifacts to retrieve or verify evidence.)

[//]: # (- Adjust general site styling: site instructions, not all scientific guides.)

[//]: # (  Add Writing Rules if changing shared article components or metadata behavior.)

[//]: # ()

[//]: # (## Additional instructions)

[//]: # ()

[//]: # (Before editing a Notes article itself, read that article and its versioning or)

[//]: # (change-control instructions. When notes are added, renamed, or removed, update)

[//]: # (this router and affected documentation links in the same task.)

[//]: # ()

[//]: # (For Astro setup, content APIs, and localhost behavior, also read)

[//]: # ([site/README.md]&#40;site/README.md&#41;. Before building or deploying published run)

[//]: # (assets, also read [Publishing]&#40;tools/publishing/README.md&#41;.)

Follow any additional `AGENTS.md` in the directory you work in.
