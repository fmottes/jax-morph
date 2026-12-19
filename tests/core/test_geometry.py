import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax_morph.core import geometry as geo


def test_free_space_displacement_and_shift():
    disp, shift = geo.free_space()
    a, b = jnp.array([1.0, 2.0]), jnp.array([0.0, 0.0])
    assert np.allclose(disp(a, b), [1.0, 2.0])
    assert np.allclose(shift(a, jnp.array([1.0, 1.0])), [2.0, 3.0])


def test_pairwise_displacements():
    disp, _ = geo.free_space()
    pos = jnp.array([[0.0, 0.0], [1.0, 0.0], [0.0, 2.0]])
    d = geo.pairwise_displacements(pos, disp)
    assert d.shape == (3, 3, 2)
    assert np.allclose(d[0, 1], [-1.0, 0.0])  # pos[0] - pos[1]
    assert np.allclose(d[2, 0], [0.0, 2.0])
    assert np.allclose(d[0, 0], 0.0) and np.allclose(d[1, 1], 0.0)  # self displacement zero


@pytest.mark.parametrize('box', [0.0, -1.0, [1.0, 0.0], np.nan, np.inf, []])
def test_periodic_rejects_invalid_lengths(box):
    with pytest.raises(ValueError, match='finite and positive'):
        geo.periodic(box)


def test_periodic_minimum_image():
    disp, shift = geo.periodic(box=10.0)
    a, b = jnp.array([9.0, 0.0]), jnp.array([1.0, 0.0])
    assert np.allclose(disp(a, b), [-2.0, 0.0])  # wraps: 8 -> -2 (minimum image)
    assert np.allclose(shift(jnp.array([9.0, 0.0]), jnp.array([2.0, 0.0])), [1.0, 0.0])


def test_periodic_shift_accepts_integer_coordinates_in_fractional_box():
    _, shift = geo.periodic(1.5)

    np.testing.assert_allclose(shift(jnp.array([1]), jnp.array([1])), [0.5])


def test_periodic_cache_and_descriptor_preserve_box_precision():
    with jax.enable_x64(True):
        wide = geo.periodic(23.0)
    with jax.enable_x64(False):
        narrow = geo.periodic(23.0)
        assert narrow is geo.periodic(23.0)
        assert narrow is not wide
        assert geo._space_descriptor(wide)['box_dtype'] == jnp.dtype('float64').str
    with jax.enable_x64(True):
        assert wide is geo.periodic(23.0)
        assert geo._space_descriptor(narrow)['box_dtype'] == jnp.dtype('float32').str


def test_neighbor_sum_masks_self_and_dead():
    alive = jnp.array([True, True, False])
    vals = jnp.ones((3, 3, 2))  # per-pair vector contributions
    out = geo.neighbor_sum(vals, alive)
    assert out.shape == (3, 2)
    assert np.allclose(out[0], [1.0, 1.0])  # cell 0 sums only over j=1 (self & dead excluded)
    assert np.allclose(out[2], [0.0, 0.0])  # dead cell contributes nothing


def test_periodic_uses_coordinate_precision_and_keeps_only_host_box_values():
    with jax.enable_x64(True):
        box = np.array([2.5, 3.5])
        disp, shift = geo.periodic(box)
        box[:] = 1.0
        point = jnp.array([2.25, 3.25], dtype=jnp.float32)
        origin = jnp.zeros_like(point)
        assert disp(point, origin).dtype == shift(point, origin).dtype == jnp.float32
        np.testing.assert_allclose(disp(point, origin), [-0.25, -0.25])
        for fn in (disp, shift):
            assert not any(isinstance(cell.cell_contents, jax.Array) for cell in fn.__closure__)
