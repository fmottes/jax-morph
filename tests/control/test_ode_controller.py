import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jax_morph as jxm
from jax_morph.control.ode import (
    GeneNetworkConnectionist,
    GeneNetworkMWC,
    NeuralODE,
    ODEController,
    _rescaled_sigmoid,
)
from jax_morph.core.state import StateFieldSpec, build_state_from_model
from jax_morph.physics import GROWTH_RATE, SaturatingCellGrowth

_IN = (StateFieldSpec('chemical', shape=(1,), heritable=False),)
_OUT = (StateFieldSpec('secretion_rate', shape=(1,)),)


def test_ode_controller_base_is_abstract():
    with pytest.raises(TypeError):
        ODEController(_IN, _OUT, hidden_size=3, tag='x')


def test_gene_network_delta_shapes_and_finite(key):
    gn = GeneNetworkConnectionist(_IN, _OUT, hidden_size=3)
    s = build_state_from_model(gn).init_empty(capacity=2, n_space_dim=2, n_types=1)
    s = s.set('alive', s.alive.at[0].set(True))
    d = gn(s, dt=0.1, key=key)
    assert d.gene_hidden.shape == (2, 3)
    assert d.secretion_rate.shape == (2, 1)
    assert np.all(np.isfinite(np.asarray(d.gene_hidden)))


def test_explicit_parameters_are_used():
    # the constructor takes the regulatory weights directly (no random init): with a zero interaction
    # matrix and no degradation, the derivative is exactly the sigmoid of the supplied bias.
    outputs = (StateFieldSpec('genes', shape=(2,)),)
    b = jnp.array([-2.0, 3.0])
    gn = GeneNetworkConnectionist((), outputs, hidden_size=0, b=b, gamma=0.0)
    derivative = gn.vector_field(0.0, jnp.zeros((1, 2)), jnp.zeros((1, 0)))
    assert np.allclose(np.asarray(derivative), np.asarray(_rescaled_sigmoid(b))[None, :])


def test_list_matrix_stays_static_leaf():
    # a matrix passed as a Python list is stored verbatim, so it is a non-array (static, frozen) leaf
    # that training skips; jnp.asarray at point of use lets it still drive the vector field.
    outputs = (StateFieldSpec('genes', shape=(1,)),)
    gn = GeneNetworkConnectionist((), outputs, hidden_size=0, W_gene=[[0.5]])
    assert gn.W_gene == [[0.5]]
    assert not any(eqx.is_array(leaf) for leaf in jax.tree_util.tree_leaves(gn.W_gene))
    derivative = gn.vector_field(0.0, jnp.array([[1.0]]), jnp.zeros((1, 0)))
    assert np.all(np.isfinite(np.asarray(derivative)))


def test_parameter_shape_validation():
    outputs = (StateFieldSpec('genes', shape=(2,)),)  # n_gene = 2
    with pytest.raises(ValueError):
        GeneNetworkConnectionist((), outputs, hidden_size=0, W_gene=jnp.zeros((3, 3)))


def test_connectionist_sigmoid_saturates_for_large_finite_drive():
    outputs = (StateFieldSpec('genes', shape=(2,)),)
    gn = GeneNetworkConnectionist((), outputs, hidden_size=0, b=jnp.array([-1e200, 1e200]))
    derivative = gn.vector_field(0.0, jnp.zeros((1, 2)), jnp.zeros((1, 0)))
    assert np.all(np.isfinite(np.asarray(derivative)))
    assert np.allclose(np.asarray(derivative), [[0.0, 1.0]])


def test_hidden_size_zero_allocates_no_hidden_field(key):
    gn = GeneNetworkConnectionist(_IN, _OUT, hidden_size=0)
    assert all('hidden' not in spec.name for spec in gn.state_writes())
    s = build_state_from_model(gn).init_empty(capacity=2, n_space_dim=2, n_types=1)
    s = s.set('alive', s.alive.at[0].set(True))
    d = gn(s, dt=0.1, key=key)
    assert d.secretion_rate.shape == (2, 1)
    assert np.all(np.isfinite(np.asarray(d.secretion_rate)))


def test_pathwise_gradient_reaches_controller_params(key):
    # bias the drive so the outputs move, then check grad of a scalar of the delta wrt the weights is
    # finite and nonzero (it flows through the diffrax adjoint) - the pathwise control-layer estimator.
    gn = GeneNetworkConnectionist(_IN, _OUT, hidden_size=3, b=jnp.ones((4,)))
    s = build_state_from_model(gn).init_empty(capacity=2, n_space_dim=2, n_types=1)
    s = s.set('alive', s.alive.at[0].set(True))
    grads = eqx.filter_grad(lambda m: jnp.sum(m(s, dt=0.1, key=key).secretion_rate))(gn)
    leaves = [g for g in jax.tree_util.tree_leaves(grads) if eqx.is_array(g)]
    assert leaves and all(np.all(np.isfinite(np.asarray(g))) for g in leaves)
    assert sum(float(np.abs(np.asarray(g)).sum()) for g in leaves) > 0.0


def test_neural_ode_delta_shapes_and_finite(key):
    mlp = NeuralODE.make_mlp(_IN, _OUT, hidden_size=3, key=key, width=8, depth=1)
    node = NeuralODE(_IN, _OUT, hidden_size=3, mlp=mlp)
    s = build_state_from_model(node).init_empty(capacity=2, n_space_dim=2, n_types=1)
    s = s.set('alive', s.alive.at[0].set(True))
    d = node(s, dt=0.1, key=key)
    assert d.ode_hidden.shape == (2, 3)
    assert d.secretion_rate.shape == (2, 1)
    assert np.all(np.isfinite(np.asarray(d.ode_hidden)))


def test_neural_ode_make_mlp_and_size_validation(key):
    mlp = NeuralODE.make_mlp(_IN, _OUT, hidden_size=2, key=key, width=8, depth=1)
    node = NeuralODE(_IN, _OUT, hidden_size=2, mlp=mlp)
    assert node.mlp.in_size == 1 + 3  # in_size 1 + evolving (hidden 2 + out 1)
    assert node.mlp.out_size == 3
    with pytest.raises(ValueError):
        NeuralODE(_IN, _OUT, hidden_size=5, mlp=mlp)  # mlp sized for hidden_size=2, not 5


@pytest.mark.parametrize('x64', [False, True])
def test_mwc_integer_log_parameters_stay_static(x64):
    with jax.enable_x64(x64):
        gn = GeneNetworkMWC(_IN, _OUT, log_rho=[0], log_tau=[0], log_K_gene=[[0]], log_K_in=[[0]])
        values = jnp.ones((1, 1))
        derivative = eqx.filter_jit(gn.vector_field)(0.0, values, values)
        np.testing.assert_allclose(derivative, [[-0.5]])
        assert derivative.dtype == values.dtype
        assert isinstance(gn.log_rho, list)


def test_gene_network_mwc_delta_shapes_and_finite(key):
    drivers = (StateFieldSpec('maternal', shape=(3,)),)
    genes = (StateFieldSpec('gap', shape=(2,)),)
    gn = GeneNetworkMWC(drivers, genes)
    assert all('hidden' not in spec.name for spec in gn.state_writes())
    s = build_state_from_model(gn).init_empty(capacity=2, n_space_dim=2, n_types=1)
    s = s.set('alive', s.alive.at[0].set(True))
    d = gn(s, dt=0.1, key=key)
    assert d.gap.shape == (2, 2)
    assert np.all(np.isfinite(np.asarray(d.gap)))


def test_gene_network_mwc_supports_latent_genes(key):
    drivers = (StateFieldSpec('maternal', shape=(3,)),)
    genes = (StateFieldSpec('gap', shape=(2,)),)
    gn = GeneNetworkMWC(drivers, genes, hidden_size=4)
    assert jnp.asarray(gn.H_gene).shape == (6, 6)
    s = build_state_from_model(gn).init_empty(capacity=2, n_space_dim=2, n_types=1)
    s = s.set('alive', s.alive.at[0].set(True))
    d = gn(s, dt=0.1, key=key)
    assert d.gene_hidden.shape == (2, 4)
    assert d.gap.shape == (2, 2)
    assert np.all(np.isfinite(np.asarray(d.gene_hidden)))


def test_gene_network_mwc_log_parameters_remain_finite_at_dtype_limits():
    drivers = (StateFieldSpec('maternal', shape=(1,)),)
    genes = (StateFieldSpec('gap', shape=(1,)),)
    gn = GeneNetworkMWC(
        drivers,
        genes,
        log_rho=jnp.full((1,), 1000.0),
        log_tau=jnp.full((1,), -1000.0),
        log_K_gene=jnp.full((1, 1), -1000.0),
        log_K_in=jnp.full((1, 1), -1000.0),
    )
    derivative = gn.vector_field(0.0, jnp.ones((1, 1)), jnp.ones((1, 1)))
    assert np.all(np.isfinite(np.asarray(derivative)))


@pytest.mark.parametrize('log_tau', [-1000.0, -80.0])
def test_gene_network_mwc_float32_tiny_lifetime_keeps_finite_values_and_gradients(log_tau):
    with jax.enable_x64(False):
        genes = (StateFieldSpec('gap', shape=(1,)),)
        evolving = jnp.array([[0.0], [1.0], [8.0]])
        inputs = jnp.zeros((3, 0))

        def evaluate(lifetime):
            gn = GeneNetworkMWC((), genes, log_tau=lifetime)
            derivative = gn.vector_field(0.0, evolving, inputs)
            return derivative.sum(), derivative

        evaluate_with_grad = eqx.filter_jit(jax.value_and_grad(evaluate, has_aux=True))
        (_, derivative), gradient = evaluate_with_grad(jnp.array([log_tau]))

    assert derivative.dtype == jnp.float32
    assert np.all(np.isfinite(np.asarray(derivative)))
    assert float(derivative[0, 0]) == 0.5
    assert float(derivative[1, 0]) < 0.0
    expected_grad = 0.0 if log_tau == -1000.0 else 9.0 * np.exp(-log_tau)
    np.testing.assert_allclose(gradient, [expected_grad], rtol=1e-6)


def test_gene_network_mwc_finite_with_tiny_thresholds_and_large_genes():
    # tiny thresholds (K -> dtype min) with large genes overflow g/K to +inf; a mixed-sign
    # interaction row then risks (+inf) + (-inf) = NaN in the occupancy sum. The clamped ratio must
    # keep the vector field finite under the always-on jax_debug_nans.
    genes = (StateFieldSpec('gap', shape=(2,)),)
    gn = GeneNetworkMWC(
        (),
        genes,
        log_K_gene=jnp.full((2, 2), -1000.0),
        H_gene=jnp.array([[1.0, -1.0], [-1.0, 1.0]]),
    )
    derivative = gn.vector_field(0.0, jnp.full((1, 2), 1e6), jnp.zeros((1, 0)))
    assert np.all(np.isfinite(np.asarray(derivative)))


def test_controller_composes_in_model_and_masks_dead_cells(key):
    # a controller output field feeds a downstream physics step, and the model alive-masks the
    # controller's dynamic delta so dead cells are never integrated.
    gn = GeneNetworkConnectionist(_IN, (GROWTH_RATE,), hidden_size=1, b=jnp.ones((2,)))
    model = jxm.Model([gn, SaturatingCellGrowth(max_radius=1.0)])
    s = build_state_from_model(model).init_empty(capacity=3, n_space_dim=2, n_types=1)
    s = s.update(alive=s.alive.at[:2].set(True), radius=s.radius.at[:2].set(0.3))
    out = model(s, dt=0.5, key=key)
    assert np.all(np.isfinite(np.asarray(out.growth_rate)))
    assert not np.isclose(float(out.growth_rate[0]), float(s.growth_rate[0]))  # alive cell updated
    assert float(out.growth_rate[2]) == float(s.growth_rate[2])  # dead cell masked (unchanged)


def test_controller_adaptive_solve_depends_only_on_live_cells():
    class DecayController(ODEController):
        def vector_field(self, t, evolving, inputs):
            return -inputs * evolving

    inputs = (StateFieldSpec('decay'),)
    outputs = (StateFieldSpec('level'),)
    model = jxm.Model([DecayController(inputs, outputs, hidden_size=0, tag='decay')])
    state_type = build_state_from_model(model)
    compact = state_type.init_empty(capacity=1, n_space_dim=1, n_types=1)
    compact = compact.update(
        alive=jnp.array([True]), level=jnp.array([1.0]), decay=jnp.array([5.0])
    )
    padded = state_type.init_empty(capacity=3, n_space_dim=1, n_types=1)
    padded = padded.update(
        alive=jnp.array([True, False, False]),
        level=jnp.array([1.0, 2.0, 3.0]),
        decay=jnp.array([5.0, 1e6, 1e6]),
    )

    compact_out = jxm.simulate(model, compact, n_steps=1, dt=1.0)
    padded_out = jxm.simulate(model, padded, n_steps=1, dt=1.0)

    np.testing.assert_allclose(compact_out.level, [np.exp(-5.0)], rtol=5e-4)
    np.testing.assert_allclose(padded_out.level[:1], compact_out.level, rtol=1e-10)
    np.testing.assert_array_equal(padded_out.level[1:], padded.level[1:])


@pytest.mark.parametrize('mode', ['single', 'summed_batch', 'per_trajectory', 'nested_batch'])
@pytest.mark.parametrize('validate_domain', [False, True])
def test_controller_dead_slots_do_not_poison_live_gradients(mode, validate_domain):
    class PositiveDomainController(ODEController):
        rate: jax.Array

        def __init__(self, rate):
            self.rate = rate
            super().__init__(
                (StateFieldSpec('scale'),),
                (StateFieldSpec('level'),),
                hidden_size=0,
                tag='positive',
            )

        def vector_field(self, t, evolving, inputs):
            if validate_domain:
                evolving = eqx.error_if(
                    evolving, jnp.any(evolving <= 0), 'positive levels required'
                )
            return -self.rate / (evolving * inputs)

    rate = jnp.array(1.0)
    model = jxm.Model([PositiveDomainController(rate)])
    empty = build_state_from_model(model).init_empty(capacity=3, n_space_dim=1, n_types=1)
    padded = empty.update(
        alive=jnp.array([False, True, False]),
        level=jnp.array([0.0, 2.0, 3.0]),
        scale=jnp.array([0.0, 1.0, 0.0]),
    )
    batch = jax.tree.map(lambda a, b: jnp.stack((a, b)), padded, empty)
    dt = 0.1

    def rollout(parameter, start):
        model = jxm.Model([PositiveDomainController(parameter)])
        return jxm.simulate(model, start, n_steps=1, dt=dt).level[1]

    expected = np.sqrt(4.0 - 2.0 * dt)
    if mode in ('per_trajectory', 'nested_batch'):
        evaluate = jax.vmap(jax.value_and_grad(rollout), in_axes=(None, 0))
        expected_values, expected_gradients = [expected, 0.0], [-dt / expected, 0.0]
        if mode == 'nested_batch':
            batch = jax.tree.map(lambda s, b: jnp.stack((jnp.stack((s, s)), b)), empty, batch)
            evaluate = jax.vmap(evaluate, in_axes=(None, 0))
            expected_values = [[0.0, 0.0], expected_values]
            expected_gradients = [[0.0, 0.0], expected_gradients]
        value, gradient = eqx.filter_jit(evaluate)(rate, batch)
        np.testing.assert_allclose(value, expected_values, rtol=1e-7)
        np.testing.assert_allclose(gradient, expected_gradients, rtol=1e-6)
    else:

        def live_level(parameter):
            if mode == 'summed_batch':
                return jax.vmap(rollout, in_axes=(None, 0))(parameter, batch).sum()
            return rollout(parameter, padded)

        value, gradient = eqx.filter_jit(jax.value_and_grad(live_level))(rate)
        np.testing.assert_allclose(value, expected, rtol=1e-7)
        np.testing.assert_allclose(gradient, -dt / expected, rtol=1e-6)


def test_controller_multi_output_and_scalar_field_split(key):
    # the delta-splitting loop handles several output fields, including a scalar (shape ()) one.
    outputs = (StateFieldSpec('scalar_out'), StateFieldSpec('vector_out', shape=(2,)))
    gn = GeneNetworkConnectionist(_IN, outputs, hidden_size=1)
    s = build_state_from_model(gn).init_empty(capacity=2, n_space_dim=2, n_types=1)
    s = s.set('alive', s.alive.at[0].set(True))
    d = gn(s, dt=0.1, key=key)
    assert d.scalar_out.shape == (2,)  # scalar field -> per-cell scalar (chunk[:, 0])
    assert d.vector_out.shape == (2, 2)  # vector field -> reshaped
    assert np.all(np.isfinite(np.asarray(d.scalar_out)))
    assert np.all(np.isfinite(np.asarray(d.vector_out)))


def test_controller_with_no_drivers(key):
    # input_specs=() : a controller with no external drivers still integrates and writes its outputs.
    gn = GeneNetworkConnectionist((), _OUT, hidden_size=2)
    assert jnp.asarray(gn.W_in).shape == (3, 0)  # n_gene = 2 latent + 1 observed, n_in = 0
    s = build_state_from_model(gn).init_empty(capacity=2, n_space_dim=2, n_types=1)
    s = s.set('alive', s.alive.at[0].set(True))
    d = gn(s, dt=0.1, key=key)
    assert d.secretion_rate.shape == (2, 1)
    assert np.all(np.isfinite(np.asarray(d.secretion_rate)))


def _assert_grad_finite_and_nonzero(grads):
    leaves = [g for g in jax.tree_util.tree_leaves(grads) if eqx.is_array(g)]
    assert leaves and all(np.all(np.isfinite(np.asarray(g))) for g in leaves)
    assert sum(float(np.abs(np.asarray(g)).sum()) for g in leaves) > 0.0


def test_neural_ode_pathwise_gradient(key):
    mlp = NeuralODE.make_mlp(_IN, _OUT, hidden_size=2, key=key, width=8, depth=1)
    node = NeuralODE(_IN, _OUT, hidden_size=2, mlp=mlp)
    s = build_state_from_model(node).init_empty(capacity=2, n_space_dim=2, n_types=1)
    s = s.set('alive', s.alive.at[0].set(True))
    grads = eqx.filter_grad(lambda m: jnp.sum(m(s, dt=0.1, key=key).secretion_rate))(node)
    _assert_grad_finite_and_nonzero(grads)


def test_gene_network_mwc_pathwise_gradient(key):
    drivers = (StateFieldSpec('maternal', shape=(2,)),)
    genes = (StateFieldSpec('gap', shape=(2,)),)
    gn = GeneNetworkMWC(drivers, genes, hidden_size=1)
    s = build_state_from_model(gn).init_empty(capacity=2, n_space_dim=2, n_types=1)
    s = s.update(
        alive=s.alive.at[0].set(True), maternal=s.maternal.at[0].set(jnp.array([1.0, 0.5]))
    )
    grads = eqx.filter_grad(lambda m: jnp.sum(m(s, dt=0.1, key=key).gap))(gn)
    _assert_grad_finite_and_nonzero(grads)
