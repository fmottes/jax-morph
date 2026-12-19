"""Regression checks for low-precision execution, also run in the default x64 suite."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import k0e, k1e

import jax_morph as jxm
from jax_morph.control import GeneNetworkMWC
from jax_morph.physics import Death, Division, FreeScreenedDiffusion, SaturatingCellGrowth


@pytest.fixture(autouse=True)
def float32_defaults():
    with jax.enable_x64(False):
        yield


@pytest.mark.parametrize('level', [0.0, 1.0, 8.0])
def test_mwc_threshold_and_concentration_gradients(level):
    spec = jxm.StateFieldSpec('gene', shape=(1,))

    def field(params):
        log_k, x = params
        gn = GeneNetworkMWC(
            (jxm.StateFieldSpec('driver', shape=(1,)),),
            (spec,),
            H_gene=[[0.01]],
            H_in=[[0.02]],
            log_K_gene=log_k,
            log_K_in=log_k,
        )
        return gn.vector_field(0.0, x, x).sum()

    params = (jnp.array([[-50.0]]), jnp.array([[level]]))
    value, (dk, dx) = eqx.filter_jit(eqx.filter_value_and_grad(field))(params)
    k = np.exp(-50.0)
    p = 1 / (1 + np.exp(-0.03 * np.log1p(level / k)))
    slope = 0.03 * p * (1 - p) / (k + level)
    np.testing.assert_allclose(value, p - level, rtol=1e-5)
    np.testing.assert_allclose(dk, -level * slope, rtol=1e-5)
    np.testing.assert_allclose(dx, slope * (0.5 if level == 0 else 1.0) - 1, rtol=1e-5)


@pytest.mark.parametrize('kappa', [2.0, 50.0, 100.0])
def test_screened_disk_value_and_radius_gradient(kappa):
    step = FreeScreenedDiffusion(n_space_dim=2, n_field_species=1, degradation=kappa**2)
    s = jxm.build_state_from_model(step).init_empty(capacity=1, n_space_dim=2, n_types=1)
    s = s.update(alive=jnp.ones(1, bool), secretion_rate=jnp.ones((1, 1)))

    def concentration(radius):
        return step(s.set('radius', radius), dt=1.0, key=None).chemical.sum()

    def reference(a):
        z = kappa * a
        return k0e(z) / (2 * np.pi * z * k1e(z))

    value, grad = eqx.filter_jit(eqx.filter_value_and_grad(concentration))(jnp.ones(1))
    np.testing.assert_allclose(value, reference(1.0), rtol=1e-5)
    np.testing.assert_allclose(grad, (reference(1.001) - reference(0.999)) / 0.002, rtol=2e-5)


@pytest.mark.parametrize(
    'step, rate, action, eligible',
    [
        (Death(), 'death_rate', 'died', 'die_eligible'),
        (Division(n_space_dim=2), 'division_rate', 'divided', 'divide_eligible'),
    ],
)
def test_half_precision_hazard_product(step, rate, action, eligible):
    s = jxm.build_state_from_model(step).init_empty(capacity=1, n_space_dim=2, n_types=1)
    trace = {action: jnp.zeros(1, jnp.float16), eligible: jnp.ones(1, jnp.float16)}
    score = lambda x: step.logp(s.set(rate, x), trace, 2.0)
    value, grad = eqx.filter_jit(eqx.filter_value_and_grad(score))(
        jnp.array([40000.0], jnp.float16)
    )
    assert value == -80000.0
    assert grad[0] == -2.0


def test_small_growth_increment():
    step = SaturatingCellGrowth()
    s = jxm.build_state_from_model(step).init_empty(capacity=1, n_space_dim=2, n_types=1)
    s = s.update(growth_rate=jnp.array([1e-8]), radius=jnp.array([0.001]))
    np.testing.assert_allclose(step(s, dt=1.0, key=None).radius, [9.99e-9], rtol=1e-6)


def test_large_mwc_threshold_retains_ratio_with_large_input():
    gene = jxm.StateFieldSpec('gene', shape=(1,))
    driver = jxm.StateFieldSpec('driver', shape=(1,))
    gn = GeneNetworkMWC((driver,), (gene,), H_in=[[1.0]], log_K_in=[[87.0]])
    value = gn.vector_field(0.0, jnp.zeros((1, 1)), jnp.array([[1e37]]))
    ratio = 1e37 / np.exp(87.0)
    np.testing.assert_allclose(value, (1 + ratio) / (2 + ratio), rtol=1e-5)


@pytest.mark.parametrize(
    'step, rate', [(Death(), 'death_rate'), (Division(n_space_dim=2), 'division_rate')]
)
def test_integer_rates_still_produce_floating_probabilities(step, rate):
    s = jxm.build_state_from_model(step).init_cells(position=[[0.0, 0.0]])
    probability = step._dist(s.set(rate, jnp.ones(1, dtype=int)), 0.5)
    np.testing.assert_allclose(probability, -np.expm1(-0.5), rtol=1e-6)
