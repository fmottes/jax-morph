# Basic usage

A jax-morph simulation starts with an ordered `Model`, a state class synthesized from that model,
and an explicitly initialized state. This minimal model grows one cell toward a target radius.

```python
import jax_morph as jxm

model = jxm.Model(
    [
        jxm.physics.SaturatingCellGrowth(max_radius=1.0),
    ]
)

State = jxm.build_state_from_model(model, name='growth')
state = State.init_cells(
    position=[[0.0, 0.0]], capacity=8, radius=0.5, celltype=[[1.0]], growth_rate=0.4
)

final = jxm.simulate(model, state, n_steps=20, dt=0.1)
print(final.radius[0], final.t)
```

`build_state_from_model` combines the always-present cell fields with every field declared by the
model's steps. `init_cells` marks the supplied positions alive and broadcasts the other values
over those cells. Spare slots retain their defaults. With a `celltype` array of shape
`(count, n_types)` or a shared vector of shape `(n_types,)`, the last dimension sets the type
count. An explicit `n_types` must match it. Without either argument, the type count is one.
Use `init_empty` and `update` for arbitrary slot layouts or global fields.

Use `print(model.summary())` to inspect execution order, declared fields and stochastic traces.
Division also copies heritable fields from each mother according to the model's state schema.
When wiring a controller to a diffusion step, reuse `diffusion.field_spec` and
`diffusion.source_spec`. For virial pressure use `jxm.physics.STRESS`.

For a stochastic model, pass a JAX PRNG key to `simulate`. Set `history=True` when a complete
trajectory is needed for analysis, persistence, or `trajectory_logp` scoring. Extract one state with
`history.frame(i)`, where 0 selects the initial state and -1 selects the final state.

For larger groups of cells, [neighbor lists](neighbors.md) can speed up short-range
interactions and reduce memory use. If cells grow, choose the search radius using
their largest expected size.

The [Key Concepts](concepts.md) guide explains the three step types and macro-step
ordering. [Writing a Custom Step](extending.md) gives the complete extension contract.
