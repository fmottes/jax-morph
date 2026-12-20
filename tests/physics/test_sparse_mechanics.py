import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jax_morph as jxm
from jax_morph import physics as p
from jax_morph.core.geometry import NeighborConfig

CONFIG = NeighborConfig(2.75, 4, dr_threshold=0.25)


def _state(model, space=None):
    return jxm.build_state_from_model(model).init_cells(
        position=[[0.0, 0.0], [0.93, 0.05], [0.15, 1.02], [4.0, 3.0]],
        radius=[0.49, 0.5, 0.53, 0.46],
        capacity=8,
        space=space,
    )


@pytest.mark.parametrize(
    'potential', [p.Morse, p.Harmonic, p.Hertzian, p.SoftSphere, p.LennardJones]
)
def test_sparse_derivatives(potential):
    coupling = jxm.StateFieldSpec('strength')
    state = _state(
        jxm.Model([p.VirialStress(potential(coupling))]), jxm.geometry.periodic([5.0, 4.0])
    )
    state = state.set('strength', jnp.arange(8, dtype=float) + 1)

    @eqx.filter_jit
    def metrics(config, state):
        pot = potential(coupling, neighbors=config)

        def energy(x, r, v):
            return pot.total_energy(x, state.update(radius=r, strength=v))

        pos = state.position + 0.02 * jnp.sin(state.position)
        args = pos, state.radius, state.strength
        grad = eqx.filter_grad(lambda a: energy(*a))
        return (
            energy(*args),
            pot.forces(state),
            pot.virial_pressure(state),
            *grad(args),
            jax.jvp(lambda x: grad((x, *args[1:]))[0], (pos,), (jnp.cos(pos),))[1],
        )

    for dense, sparse in zip(metrics(None, state), metrics(CONFIG, state), strict=True):
        np.testing.assert_allclose(dense, sparse, rtol=2e-5, atol=2e-5)


def test_growth_exceeding_cutoff_is_rejected():
    pot = p.Morse(neighbors=CONFIG)
    state = _state(jxm.Model([]))
    with pytest.raises(Exception, match='r_cutoff'):
        eqx.filter_jit(pot.forces)(state.set('radius', state.radius * 2)).block_until_ready()


def test_custom_pair_potential_stays_dense():
    class Custom(p.Morse):
        def mix(self, v):
            return super().mix(v) * 2

    assert Custom().neighbors is None
    with pytest.raises(TypeError, match='built-in'):
        Custom(neighbors=CONFIG)


@pytest.mark.parametrize('step', [p.BrownianDynamics, p.ActiveBrownianDynamics2D])
def test_sparse_rollout_and_scoring(step, key):
    @eqx.filter_jit
    def run(config, epsilon):
        potential = p.Morse(epsilon, neighbors=config)
        model = jxm.Model([p.VirialStress(potential), step(potential, n_space_dim=2)])
        state = _state(model)
        history = jxm.simulate(model, state, 3, dt=0.001, key=key, history=True)
        scores = jxm.trajectory_logp(model, history, dt=0.001, score='all')
        return jnp.sum(history.position**2) + scores.sum(), (
            history.position,
            history.stress,
            scores,
        )

    def result(config):
        return eqx.filter_value_and_grad(lambda e: run(config, e), has_aux=True)(jnp.array(0.5))

    for dense, sparse in zip(
        jax.tree.leaves(result(None)), jax.tree.leaves(result(CONFIG)), strict=True
    ):
        np.testing.assert_allclose(dense, sparse, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize('box', [None, 8.0])
def test_sparse_relaxation_uses_only_indexed_graph(box, monkeypatch):
    from jax_morph.physics.mechanics import relaxation

    space = jxm.geometry.periodic(box) if box else None
    state = jxm.build_state_from_model(jxm.Model([])).init_cells(
        position=[[-0.35, 0.0], [0.35, 0.0], [3.0, 1.0], [3.8, 1.0]],
        radius=0.5,
        capacity=6,
        space=space,
    )

    def solve(radius, config):
        pot = p.Harmonic(r_cutoff_frac=1.5, neighbors=config)
        start = state.set('radius', state.radius * radius)
        x, residual = p.relax_equilibrium(pot, start, f_tol=2e-6, return_residual=True)
        return state.displacement(x[1], x[0])[0], (x, residual)

    run = eqx.filter_jit(eqx.filter_value_and_grad(solve, has_aux=True))
    dense = run(jnp.array(1.0), None)

    def unexpected_dense(*args):
        pytest.fail('Sparse relaxation must not construct a dense graph')

    monkeypatch.setattr(relaxation, 'pairwise_displacements', unexpected_dense)
    monkeypatch.setattr(p.Harmonic, 'pair_params', unexpected_dense)
    sparse = run(jnp.array(1.0), NeighborConfig(1.6, 2, dr_threshold=0.1))
    for expected, actual in zip(jax.tree.leaves(dense), jax.tree.leaves(sparse), strict=True):
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-5)
    assert sparse[0][1][1] <= 2e-6
    np.testing.assert_allclose(sparse[1], 1.0, atol=1e-5)


def test_fire_checks_skin_capacity():
    state = jxm.build_state_from_model(jxm.Model([])).init_cells(
        position=[[0.0], [1.1], [2.2]], radius=0.5
    )
    pot = p.SoftSphere(neighbors=NeighborConfig(1.0, 1, dr_threshold=0.2, cell_capacity=3))
    with pytest.raises(Exception, match='max_neighbors'):
        eqx.filter_jit(p.relax_equilibrium)(pot, state).block_until_ready()


@eqx.filter_jit
def _project(state, v, potential):
    from jax_morph.physics.mechanics import relaxation

    config = potential.neighbors
    idx = jxm.geometry.neighbor_indices(state, config) if config else None
    basis, groups = relaxation._equilibrium_modes(potential, state, state.position, idx)
    return relaxation._project(v, state.alive, basis, groups), basis


@pytest.mark.parametrize('dim', [2, 3])
def test_periodic_winding_projection(dim):
    # A periodic ring winds along the diagonal. Its bonds have zero slope but
    # nonzero stiffness at contact. The ramp exercises all projection directions.
    pos = jnp.arange(5.0)[:, None] * jnp.array([0.6, 0.8, 0.0][:dim])
    state = jxm.build_state_from_model(jxm.Model([])).init_cells(
        position=pos, radius=0.5, capacity=7, space=jxm.geometry.periodic([3.0, 4.0, 5.0][:dim])
    )

    v = jnp.sin(jnp.arange(state.position.size, dtype=pos.dtype)).reshape(state.position.shape)
    dense, basis = _project(state, v, p.Harmonic(r_cutoff_frac=1.2))
    sparse, sparse_basis = _project(
        state, v, p.Harmonic(r_cutoff_frac=1.2, neighbors=NeighborConfig(1.25, 2))
    )
    if dim == 3:
        # Rotation about this straight line leaves every point fixed.
        np.testing.assert_array_equal(basis[3], 0.0)
        np.testing.assert_array_equal(sparse_basis[3], 0.0)
    np.testing.assert_allclose(dense, sparse, atol=1e-5)


def test_batched_sparse_relaxation_gradients():
    state = jxm.build_state_from_model(jxm.Model([])).init_cells(
        position=[[0.0, 0.0], [0.8, 0.0]], radius=0.5, space=jxm.geometry.periodic(4.0)
    )

    def loss(r):
        pot = p.Morse(neighbors=CONFIG)
        x = p.relax_equilibrium(
            pot, state.set('radius', jnp.full_like(state.radius, r)), f_tol=1e-5
        )
        return state.displacement(x[1], x[0])[0]

    values, grads = eqx.filter_jit(eqx.filter_vmap(eqx.filter_value_and_grad(loss)))(
        jnp.array([0.4, 0.52])
    )
    np.testing.assert_allclose(values, [0.8, 1.04], atol=1e-5)
    np.testing.assert_allclose(grads, 2.0, atol=1e-5)


def test_rebuild_on_slot_reuse(key):
    def run(config):
        potential = p.Harmonic(neighbors=config)
        model = jxm.Model(
            [
                p.VirialStress(potential),
                p.BrownianDynamics(potential, n_space_dim=2, kT=0.0),
                p.Division(n_space_dim=2),
                p.Death(),
            ]
        )
        state = jxm.build_state_from_model(model).init_cells(
            position=[[0.0, 0.0], [1.1, 0.0], [0.0, 1.2]],
            capacity=8,
            radius=0.5,
            division_rate=[1e6, 0.0, 0.0],
            death_rate=[0.0, 1e6, 0.0],
        )
        return jxm.simulate(model, state, 3, dt=0.01, key=key, history=True)

    dense, sparse = run(None), run(NeighborConfig(2.5, 7))
    np.testing.assert_array_equal(sparse.alive[:3, 1], [True, False, True])
    np.testing.assert_allclose(sparse.position, dense.position, atol=1e-6)
    np.testing.assert_allclose(sparse.stress, dense.stress, atol=1e-5)


def test_fire_rebuild_detects_new_contacts():
    state = jxm.build_state_from_model(jxm.Model([])).init_cells(
        position=[[0.0], [0.5], [1.65]], radius=0.5
    )
    config = NeighborConfig(1.0, 2, dr_threshold=0.1)

    # The third particle starts outside the buffered list, then enters contact.
    def relax(config):
        return eqx.filter_jit(p.relax_equilibrium)(
            p.SoftSphere(neighbors=config), state, f_tol=1e-5
        )

    dense, sparse = relax(None), relax(config)
    assert sparse[2, 0] > state.position[2, 0]
    np.testing.assert_allclose(sparse, dense, atol=1e-5)


@pytest.mark.parametrize(('radius', 'cutoff'), [(0.1, 0.3), (0.3, 0.9), (0.6, 1.8)])
def test_decimal_range(radius, cutoff):
    state = jxm.build_state_from_model(jxm.Model([])).init_cells(
        position=[[0.0], [cutoff]], radius=radius
    )

    @eqx.filter_jit
    def metrics(config, state):
        pot = p.Harmonic(r_cutoff_frac=1.5, neighbors=config)

        def separation(r):
            x = p.relax_equilibrium(pot, state.set('radius', r), max_steps=0)
            return x[1, 0] - x[0, 0]

        return (
            pot.forces(state),
            pot.virial_pressure(state),
            eqx.filter_grad(separation)(state.radius),
        )

    for a, b in zip(metrics(None, state), metrics(NeighborConfig(cutoff, 1), state), strict=True):
        np.testing.assert_allclose(a, b, atol=1e-6)


@pytest.mark.parametrize('typed_fraction', [False, True])
def test_lower_precision_radius_does_not_lose_contact(typed_fraction):
    with jax.enable_x64(True):
        frac = jnp.array(1.5, dtype=jnp.float64) if typed_fraction else 1.5
        state = (
            jxm.build_state_from_model(jxm.Model([]))
            .init_cells(position=[[0.0], [0.90000001]])
            .set('radius', jnp.full(2, 0.3, jnp.float32))
        )
        dense = p.Harmonic(r_cutoff_frac=frac)
        sparse = p.Harmonic(r_cutoff_frac=frac, neighbors=NeighborConfig(0.9, 1))
        assert dense.forces(state)[0, 0] > 0
        np.testing.assert_allclose(eqx.filter_jit(sparse.forces)(state), dense.forces(state))


def test_fire_rebuild_at_exact_half_skin():
    # The first pair moves apart by exactly 0.0625 each. The third cell
    # enters the buffer, so only a rebuild can detect the second neighbor.
    state = jxm.build_state_from_model(jxm.Model([])).init_cells(
        position=[[0.0], [0.75], [2.15]], radius=0.5
    )
    pot = p.Harmonic(r_cutoff_frac=1.25, neighbors=NeighborConfig(1.25, 1, 0.125))
    opts = p.RelaxationOptions(dt_start=1.0, dt_max=1.0, alpha_start=0.0)
    with pytest.raises(Exception, match='max_neighbors'):
        eqx.filter_jit(p.relax_equilibrium)(
            pot, state, max_steps=1, solver_options=opts
        ).block_until_ready()


def test_skin_roundoff_does_not_lose_contact():
    with jax.enable_x64(False):
        state = jxm.build_state_from_model(jxm.Model([])).init_cells(
            position=[[-1.0548], [-0.1548], [1.0952], [1.9952]], radius=0.5
        )
        opts = p.RelaxationOptions(dt_start=1.0, dt_max=1.0, alpha_start=0.0)

        def solve(config):
            pot = p.Harmonic(r_cutoff_frac=1.2, neighbors=config)
            return eqx.filter_jit(p.relax_equilibrium)(
                pot, state, max_steps=1, f_tol=0.0, solver_options=opts, return_residual=True
            )

        x, res = solve(NeighborConfig(1.2, 3, 0.05))
        np.testing.assert_allclose(res, solve(None)[1], atol=1e-6)
        assert x[2, 0] - x[1, 0] < 1.2


def test_periodic_skin_covers_seam_roundoff():
    with jax.enable_x64(False):
        state = jxm.build_state_from_model(jxm.Model([])).init_cells(
            position=[[99.5], [0.450004]], radius=0.3, space=jxm.geometry.periodic(100.0)
        )
        pot = p.Harmonic(r_cutoff_frac=1.5, neighbors=NeighborConfig(0.91, 1, 0.04))
        idx = eqx.filter_jit(lambda s: pot._build_neighbors(s.position, s, 0.04))(state)
        np.testing.assert_array_equal(idx[:, 0], [1, 0])


@pytest.mark.parametrize('operation', ['energy', 'pressure', 'fire'])
def test_range_check_precedes_capacity_errors(operation):
    state = jxm.build_state_from_model(jxm.Model([])).init_cells(
        position=[[0.0], [0.1], [0.2]], radius=0.5
    )
    pot = p.Harmonic(neighbors=NeighborConfig(1.0, 1, cell_capacity=1))
    run = {
        'energy': lambda s: pot.total_energy(s.position, s),
        'pressure': pot.virial_pressure,
        'fire': lambda s: p.relax_equilibrium(pot, s),
    }[operation]
    with pytest.raises(Exception, match='r_cutoff'):
        eqx.filter_jit(run)(state).block_until_ready()


def test_all_dead_relaxation():
    state = jxm.build_state_from_model(jxm.Model([])).init_empty(
        capacity=6, n_space_dim=2, n_types=1, space=jxm.geometry.periodic(5.0)
    )

    def objective(radius):
        x, res = p.relax_equilibrium(
            p.Morse(neighbors=CONFIG), state.set('radius', radius), return_residual=True
        )
        return x.sum(), res

    (value, res), grad = eqx.filter_jit(eqx.filter_value_and_grad(objective, has_aux=True))(
        state.radius
    )
    assert value == res == 0
    np.testing.assert_array_equal(grad, 0.0)


def test_disconnected_winding_components_with_dead_slots():
    # Two parallel rings cross the x boundary, with empty slots between them.
    state = jxm.build_state_from_model(jxm.Model([])).init_empty(
        capacity=12, n_space_dim=3, n_types=1, space=jxm.geometry.periodic([4.0, 8.0, 8.0])
    )
    slots = jnp.arange(12)
    pos = jnp.stack((slots // 3, 3 * (slots % 3), 0.2 * (slots // 3 % 2)), axis=1)
    state = state.update(position=pos, alive=slots % 3 != 2, radius=jnp.full(12, 0.5))

    v = jnp.sin(pos + 1)
    dense, _ = _project(state, v, p.Harmonic(r_cutoff_frac=1.3))
    sparse, _ = _project(state, v, p.Harmonic(r_cutoff_frac=1.3, neighbors=NeighborConfig(1.3, 2)))
    np.testing.assert_allclose(sparse, dense, atol=1e-5)
