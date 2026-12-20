import equinox as eqx
import jax.numpy as jnp
import numpy as np
import pytest

import jax_morph as jxm
from jax_morph.core.geometry import NeighborConfig, neighbor_indices


def _state(x, space=None, padding=0):
    return jxm.build_state_from_model(jxm.Model([])).init_cells(
        position=x, capacity=len(x) + padding, space=space
    )


# Cover free space, periodic axes with 1, 2 and 3+ bins, and a hashed large box.
@pytest.mark.parametrize(
    ('d', 'box'),
    [(1, None), (2, None), (3, None), (1, 2.5), (2, 7.1), (3, 1.5), (3, 1000.0)],
)
def test_neighbors_match_dense(d, box):
    lengths = np.arange(d) + box if box else None
    space = jxm.geometry.periodic(lengths) if box else None
    x = np.random.default_rng(41).uniform(-3, 3, (22, d))
    x[0] = x[1] = 0
    state = _state(x, space, padding=8)
    idx = eqx.filter_jit(neighbor_indices)(state, NeighborConfig(1.0, 23))
    dense = jxm.geometry.pairwise_displacements(state.position, state.displacement)
    mask = (jnp.sum(dense**2, axis=-1) < 1.0) & ~jnp.eye(len(idx), dtype=bool)
    mask &= state.alive[:, None] & state.alive[None, :]
    for row, valid in zip(np.asarray(idx), np.asarray(mask), strict=True):
        np.testing.assert_array_equal(np.sort(row[row != len(idx)]), np.flatnonzero(valid))
    disp = jxm.geometry.neighbor_displacements(state.position, state.displacement, idx)
    np.testing.assert_allclose(
        jxm.geometry.neighbor_reduce(disp, idx),
        jnp.sum(jnp.where(mask[..., None], dense, 0), axis=1),
        atol=2e-6,
    )


@pytest.mark.parametrize(('k', 'c', 'message'), [(1, 3, 'max_neighbors'), (3, 2, 'cell_capacity')])
def test_overflow_raises(k, c, message):
    with pytest.raises(Exception, match=message):
        eqx.filter_jit(neighbor_indices)(
            _state([[0.0], [0.1], [0.2]]), NeighborConfig(1.0, k, cell_capacity=c)
        ).block_until_ready()


def test_dead_padding_and_empty():
    state = _state([[0.0], [0.5]], padding=40)
    idx = eqx.filter_jit(neighbor_indices)(state, NeighborConfig(1.0, 1, cell_capacity=2))
    np.testing.assert_array_equal(idx[:2], [[1], [0]])
    np.testing.assert_array_equal(idx[2:], 42)
    empty = type(state).init_empty(capacity=0, n_space_dim=1, n_types=1)
    assert neighbor_indices(empty, NeighborConfig(1.0, 2)).shape == (0, 2)


@pytest.mark.parametrize(
    'args', [(0, 2), (np.inf, 1), (1, False), (1, 1.5), (1, 2, -1), (1, 2, 0, 0)]
)
def test_invalid_config(args):
    with pytest.raises(ValueError):
        NeighborConfig(*args)


def test_unset_cell_capacity_handles_hash_collisions():
    # Spatially separated pairs can share one hash bucket without exceeding K.
    state = _state([[float(x) + dx] for x in range(0, 32 * 256, 256) for dx in (0.0, 0.25)])
    idx = eqx.filter_jit(neighbor_indices)(state, NeighborConfig(1.0, 1))
    np.testing.assert_array_equal(idx[:, 0], np.arange(64) ^ 1)


def test_decimal_cutoff_uses_coordinate_precision():
    state = _state([[0.0], [0.9], [0.89]]).set(
        'position', jnp.array([[0.0], [0.9], [0.89]], jnp.float32)
    )
    idx = eqx.filter_jit(neighbor_indices)(state, NeighborConfig(0.9, 2))
    np.testing.assert_array_equal(idx[0], [2, 3])


@pytest.mark.parametrize(
    ('positions', 'cutoff', 'box'),
    [
        ([460.79996, 461.69995], 0.9, None),
        ([-1.00000036, -0.00000046], 1.0, 9.0),
    ],
)
def test_roundoff_at_bucket_edges(positions, cutoff, box):
    x = jnp.array(positions, jnp.float32)[:, None]
    state = _state(x, jxm.geometry.periodic(box) if box else None).set('position', x)
    assert jnp.sum(state.displacement(*x) ** 2) < jnp.float32(cutoff) ** 2
    idx = eqx.filter_jit(neighbor_indices)(state, NeighborConfig(cutoff, 1))
    np.testing.assert_array_equal(idx[:, 0], [1, 0])


def test_large_signed_coordinates_and_small_buckets():
    state = _state([[-10000.1], [-9999.9], [10004.9], [10005.1]])
    idx = eqx.filter_jit(neighbor_indices)(state, NeighborConfig(1.0, 1, cell_capacity=1))
    np.testing.assert_array_equal(idx[:, 0], [1, 0, 3, 2])
    assert idx.dtype == jnp.int32


def test_custom_space_rejected():
    state = _state([[0.0], [0.5]], (lambda a, b: a - b, lambda a, b: a + b))
    config = NeighborConfig(3.0, 1)
    with pytest.raises(ValueError, match='free_space'):
        neighbor_indices(state, config)
    with pytest.raises(ValueError, match='free_space'):
        jxm.physics.Morse(neighbors=config).forces(state)
