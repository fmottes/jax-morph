# Core abstractions

The core (`jax_morph.core`) defines the small set of generic abstractions that physics and control
build on. This page describes each abstraction and its purpose; the concrete physical steps that
instantiate them live outside the core (see the API reference). For how these pieces run together in
one macro-step, see [Key concepts](concepts.md); to implement your own step against these
abstractions, see [Writing custom steps](extending.md).

## State

The typed data a simulation carries. A state is not hand-written: it is *synthesized* from the fields
the model's steps declare, so every field is a real `jax.Array` attribute (`state.position`,
`state.custom_field`) allocated to a fixed capacity that keeps compiled rollouts statically shaped.

### StateFieldSpec

The declaration of one field: its name, shape, `scope` (`'cell'` per-cell or `'global'`), the default
that fills empty or reset slots, and whether a daughter inherits it on division. Steps pass
[`StateFieldSpec`][state] tuples around as their read/write contract; the always-present base fields
ship as prefilled specs (`POSITION`, `RADIUS`, `CELLTYPE`, `ALIVE`, `TIME`).

### BaseState

The generated state PyTree. `build_state_from_model(model)` returns and caches a [`BaseState`][state]
subclass carrying the base fields plus every field the steps require. Use `State.init_cells` to
seed live cells from positions or `State.init_empty` to allocate an empty state. Use `set` for one
field, `update` for several fields, and `deltas` for a sparse dynamic-step increment.

## Step

The atomic unit of dynamics. A step is an Equinox module that declares the fields it reads and writes
and implements one method, `__call__(state, *, dt, key) -> state`. Steps know nothing about one
another; reconciling their declarations is the model's job.

### StepType

The kind of dynamics a step contributes, which fixes how its return value is interpreted:
[`QUASISTATIC`][step] (a fast constraint solved at the current state), `DYNAMIC` (a finite-rate
increment over `dt`, returned as a sparse delta), or `DISCRETE` (an instantaneous event or reset).

### SimulationStep

The deterministic step contract: [`SimulationStep`][step] declares its dataflow through
`state_reads()` / `state_writes()` and applies itself in `__call__` according to its `step_type`.

### StochasticStep

A step that additionally samples and scores an action. A [`StochasticStep`][step] records a **trace**
(the exogenous noise plus the realized action) into ephemeral trace fields, and a single `replay`
turns a trace into the step's effect. The forward pass samples then replays; the scoring drivers
replay recorded traces with parameters live. That split is what lets one step be both a sampler and a
scorable density (`logp`).

## Model

An ordered pipeline of steps with a *validated* field dataflow. Building a [`Model`][model] checks the
steps' declarations for conflicts and synthesizes the exact state type they need. Calling it,
`model(state, *, dt, key)`, advances one hybrid macro-step (the quasistatic -> dynamic -> discrete
split). Use `model.summary()` to see each step's declared inputs, outputs and stochastic traces
in execution order. Scoring replays the choices recorded during the forward pass.

## Simulation drivers

The top-level functions that run a model across many macro-steps.

### simulate

[`simulate`][simulate] rolls a model out for `n_steps` of size `dt`, returning the final state or the
complete history. Use `history.frame(i)` to extract a state, with `0` for the initial state and
`-1` for the final state. The forward pass supports pathwise differentiation.

To tune mechanical relaxation, pass `solver_options=jxm.physics.RelaxationOptions(dt_max=0.05,
cg_tol=1e-6)` to `MechanicalRelaxation` or `relax_equilibrium`. The FIRE time steps and mixing
control the forward solve. The conjugate-gradient tolerance and iteration limit affect the
implicit gradient.

For mechanical relaxation, set `record_force_residual=True` on `MechanicalRelaxation` to record
the maximum absolute force component at the end of each FIRE solve. With `history=True`, check
`history.force_residual[..., 1:] <= f_tol` to identify converged solves. This slice skips the initial
frame and works with batched histories. If the check fails, the implicit gradient may be inaccurate.
The residual describes the quasistatic solve, before later phases update the state. For a standalone
solve, request `return_residual=True` on
`relax_equilibrium` to get the positions and the residual together.

### trajectory_logp and transition_logp

The scoring drivers for recorded stochastic choices. [`trajectory_logp`][scoring] replays a full
history while carrying a live reconstructed state across macro-steps; `transition_logp` scores one
transition against an explicitly observed conditioning state. Both return per-choice log-density
terms for a score-function gradient.

## Space

The injectable boundary conditions, stored on the state as a `displacement` / `shift` pair and read
by physics steps. [`free_space`][geometry] (unbounded) and `periodic(box)` are provided. In a
periodic box, the model wraps positions after applying the summed dynamic displacement. Division and
mechanical relaxation also wrap positions as they move cells. Pairwise calculations use the
minimum-image displacement. Custom steps that assign positions directly can use `state.shift` to
apply a displacement in the chosen space. For custom steps, `neighbor_sum` sums contributions
from all live pairs. For short-range interactions, [neighbor lists](neighbors.md) let you
use `neighbor_reduce` to sum only nearby contributions.

## Autodiff primitives

The differentiability toolkit steps reach for: numerically-safe ops ([`safe_norm`][ad-utils],
`safe_log`, `safe_divide`), forward-exact / backward-smooth **straight-through** estimators for
discrete operations (`heaviside_st`, `argmax_st`, the `sample_*_st` samplers), and log-density
helpers (`bernoulli_logp`, `categorical_logp`, `gaussian_logp`). The invariant: a straight-through
function's forward output is bit-identical to the exact op, and only its backward pass uses the
smooth surrogate.

## Serialization

Versioned, non-executable save/load for models, states, and trajectories. The format pairs JSON
metadata with NPY numeric payloads and never uses pickle or runs artifact-supplied code.
[`TrajectoryRecord`][serialization] bundles a stacked history with the metadata needed to reload it.

[state]: api/core/state.md
[step]: api/core/step-primitives.md
[model]: api/core/model.md
[simulate]: api/core/simulate.md
[scoring]: api/core/scoring.md
[geometry]: api/core/geometry.md
[ad-utils]: api/core/utilities.md
[serialization]: api/serialization.md
