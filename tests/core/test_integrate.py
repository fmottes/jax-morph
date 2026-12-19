import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from jax_morph.core.geometry import free_space, periodic
from jax_morph.core.simulate import simulate
from jax_morph.core.state import POSITION, RADIUS, build_state_from_model
from jax_morph.core.step import Model, SimulationStep, StepType


class GrowRate(SimulationStep):
    step_type = StepType.DYNAMIC
    rate: float

    def state_writes(self):
        return (RADIUS,)

    def __call__(self, state, *, dt, key):
        # a dynamic step returns its own dt-scaled increment as a sparse delta state
        return state.deltas(radius=self.rate * dt * jnp.ones_like(state.radius))


class Drift(SimulationStep):
    step_type = StepType.DYNAMIC
    speed: float

    def state_writes(self):
        return (POSITION,)

    def __call__(self, state, *, dt, key):
        return state.deltas(position=self.speed * dt * jnp.ones_like(state.position))


def test_two_dynamic_writers_accumulate_and_step(key):
    model = Model([GrowRate(1.0), GrowRate(2.0)])
    s = build_state_from_model(model).init_empty(capacity=3, n_space_dim=2, n_types=1)
    s = s.set('alive', s.alive.at[0].set(True))  # seed one live cell (empty state otherwise)
    r0 = float(s.radius[0])
    s2 = model(s, dt=0.5, key=key)
    # dr = (1 + 2) * 0.5 = 1.5 on the live cell; the dead slot is untouched; t advances by dt
    assert np.isclose(float(s2.radius[0]), r0 + 1.5)
    assert np.isclose(float(s2.radius[1]), 0.0)  # dead cell untouched (alive-masked)
    assert np.isclose(float(s2.t), 0.5)


def test_periodic_rollout_wraps_summed_live_motion_and_keeps_dead_slots():
    model = Model([Drift(0.2), Drift(0.3)])
    state = build_state_from_model(model).init_empty(
        capacity=2, n_space_dim=1, n_types=1, space=periodic(1.0)
    )
    state = state.update(
        alive=jnp.array([True, False]), position=jnp.array([[0.9], [1.5]], dtype=jnp.float32)
    )

    result = simulate(model, state, n_steps=1)

    assert result.position.dtype == state.position.dtype
    np.testing.assert_allclose(result.position, [[0.4], [1.5]], atol=1e-7)


def test_custom_shift_receives_only_valid_dynamic_motion_in_mixed_batch():
    class RadiusDrift(SimulationStep):
        step_type = StepType.DYNAMIC

        def state_reads(self):
            return (RADIUS,)

        def state_writes(self):
            return (POSITION,)

        def __call__(self, state, *, dt, key):
            return state.deltas(position=dt * state.radius[:, None])

    def shift(position, displacement):
        invalid = jnp.any(position <= 0) | jnp.any(jnp.abs(displacement) > 0.5)
        return eqx.error_if(position + displacement, invalid, 'out of the chart')

    model = Model([RadiusDrift()])
    empty = build_state_from_model(model).init_empty(
        capacity=2, n_space_dim=1, n_types=1, space=(free_space()[0], shift)
    )
    padded = empty.update(
        alive=jnp.array([True, False]),
        position=jnp.array([[2.0], [-8.0]]),
        radius=jnp.array([0.2, 9.0]),
    )
    batch = jax.tree.map(lambda a, b: jnp.stack((a, b)), padded, empty)
    rollout = eqx.filter_jit(jax.vmap(lambda state: simulate(model, state, n_steps=1).position))

    np.testing.assert_allclose(rollout(batch), [[[2.2], [-8.0]], [[0.0], [0.0]]])

    def from_positions(positions):
        return rollout(batch.set('position', positions))

    _, tangent = jax.jvp(from_positions, (batch.position,), (jnp.ones_like(batch.position),))
    np.testing.assert_array_equal(tangent, jnp.ones_like(batch.position))
