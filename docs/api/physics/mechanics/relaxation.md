To reuse a [neighbor list](../../../neighbors.md#reuse-the-list-during-relaxation) during FIRE,
set a positive `dr_threshold` on the potential's neighbor configuration.
The gradient calculation builds one list at the relaxed positions and reuses it.

::: jax_morph.physics.MechanicalRelaxation
    options:
        members:
            - state_reads
            - state_writes

---

::: jax_morph.physics.RelaxationOptions

---

::: jax_morph.physics.relax_equilibrium
