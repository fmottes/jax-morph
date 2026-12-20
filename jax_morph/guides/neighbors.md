# Neighbor lists

By default, jax-morph checks every pair of cells. For a large population where each
cell interacts with only a few others, a **neighbor list** can save time and memory.
For small groups, checking every pair is often faster.

## Turn on a neighbor list

Suppose your cells have radius 0.5. The default Morse potential reaches 2.5 times
the distance at which two cells touch. Here that gives a search radius of 2.5.

```python
import jax_morph as jxm

config = jxm.geometry.NeighborConfig(r_cutoff=2.5, max_neighbors=48)
potential = jxm.physics.Morse(neighbors=config)
step = jxm.physics.BrownianDynamics(potential, n_space_dim=2)
```

Use the step in your model as usual. The same potential works with mechanical
relaxation and virial stress in free space or a periodic box.
Each simulation step starts a fresh search, so the list follows births and deaths.
Remove `neighbors=config` to go back to checking every pair.

## Choose the search radius

Size `r_cutoff` for the **largest radius a cell can reach**, including growth.
Each pair still interacts only over the range set by the potential.

| Potential | Minimum search radius |
| --- | --- |
| `SoftSphere`, `Hertzian` | Twice the largest cell radius |
| `Morse`, `Harmonic`, `LennardJones` | Twice the largest cell radius times `r_cutoff_frac` |

For example, if cells grow to radius 0.6, use at least `2 * 0.6 * 2.5 = 3.0`
for the default Morse potential.

## Allow for crowded cells

`max_neighbors` sets how many neighbors **one cell** can have. The example allows
48. A tightly packed cluster or a 3D simulation may need more. Leave room for
cells right at the cutoff, which the search may include to avoid rounding errors.

If a run stops with an error, increase the setting named in the message and rerun.

- `r_cutoff` means the search no longer covers the full interaction range.
- `max_neighbors` means a cell had more neighbors than the list could hold.
- `cell_capacity` limits how many cells can share a search bucket. Leave it unset
  unless you need that limit.

## Reuse the list during relaxation

FIRE moves cells in small steps. Give the search a little extra room so it can
reuse the list as cells move.

```python
config = jxm.geometry.NeighborConfig(r_cutoff=2.5, max_neighbors=48, dr_threshold=0.2)
relax = jxm.physics.MechanicalRelaxation(jxm.physics.Morse(neighbors=config))
```

Here FIRE searches out to 2.7 and rebuilds the list when any cell moves at least
0.1 from where it was at the last search. Cells in the extra 0.2 count toward
`max_neighbors`. The default `dr_threshold=0` rebuilds on every iteration.

## When does it help?

In a test of 50 FIRE iterations with 4,096 cells, reusing the list was about four
times as fast as checking every pair on a T4 GPU. With 576 cells, checking every
pair was faster on that GPU, while reuse was faster on our CPU. Try both on your
own model.

Gradients through long simulations can still use a lot of memory. Try
`simulate(..., checkpoint=True)` to save memory by recomputing steps during
the backward pass.

[Notebook 07](example-notebooks/07_neighbor_lists.ipynb) shows how to check the
results and time both versions. For a custom interaction, see
[finite-range neighbors](extending.md#finite-range-neighbors).
