"""Space (boundary conditions) and dense or sparse pairwise geometry.

The space (``displacement`` / ``shift``) is injectable at state construction - ``free_space()``
(default) or ``periodic(box)`` - and physics steps read ``state.displacement``. Whether a given
physics module is valid in a given space is the user's responsibility; the library does not police
modeling choices (e.g. the free-space ``FreeScreenedDiffusion`` paired with ``periodic`` is a
modeling error, documented on the step, not enforced).
"""

import jax
import jax.numpy as jnp
import numpy as np

from .ad_utils import _live_operands
from .neighbors import NeighborConfig, _build

__all__ = [
    'free_space',
    'periodic',
    'pairwise_displacements',
    'neighbor_sum',
    'NeighborConfig',
    'neighbor_indices',
    'neighbor_displacements',
    'neighbor_reduce',
]


def _free_displacement(Ra, Rb):
    return Ra - Rb


def _free_shift(R, dR):
    return R + dR


def free_space():
    """Free-space (unbounded) metric: displacement = Ra - Rb, shift = R + dR.

    Returns the same module-level singleton functions on every call. The state stores the space as
    static fields (``displacement``/``shift``), so sharing one identity keeps every free-space state
    the same PyTree structure - a jitted ``simulate``/``logp`` compiles once, not once per initial
    state.

    Returns:
        A ``(displacement, shift)`` pair implementing an unbounded space.
    """
    return _free_displacement, _free_shift


_PERIODIC_CACHE: dict = {}


def periodic(box):
    """Periodic orthorhombic box of side lengths ``box`` (scalar or (dim,)); minimum-image.

    Memoised on the box value and dtype so equal boxes at the same precision share one static
    space identity and do not force a recompile. The cached box values live on the host.
    Both operations use the floating-point precision of their coordinates.

    Args:
        box: Scalar side length or vector of per-axis side lengths.

    Returns:
        A memoized ``(displacement, shift)`` pair implementing minimum-image wrapping.

    Raises:
        ValueError: If the box is empty or any length is nonfinite or nonpositive.
    """
    box = np.asarray(box, dtype=jnp.result_type(float))
    if not box.size or not np.all(np.isfinite(box) & (box > 0)):
        raise ValueError('Box must be nonempty with finite and positive lengths')
    size = float(box) if box.ndim == 0 else tuple(float(v) for v in box.reshape(-1))
    key = (size, box.dtype.str)
    cached = _PERIODIC_CACHE.get(key)
    if cached is not None:
        return cached

    def displacement(Ra, Rb):
        d = Ra - Rb
        lengths = jnp.asarray(size, dtype=jnp.result_type(d, 1.0))
        return d - lengths * jnp.round(d / lengths)

    def shift(R, dR):
        position = R + dR
        lengths = jnp.asarray(size, dtype=jnp.result_type(position, 1.0))
        return jnp.mod(position, lengths)

    return _PERIODIC_CACHE.setdefault(key, (displacement, shift))


def _periodic_box_key(displacement, shift):
    """Find the box value and dtype associated with a built-in periodic space, if any."""
    for key, cached_space in tuple(_PERIODIC_CACHE.items()):
        if displacement is cached_space[0] and shift is cached_space[1]:
            return key
    return None


def _shift_selected(shift, positions, displacements, selected):
    """Apply a space's shift to selected slots and keep the other positions."""
    mask = selected[:, None]
    if shift is _free_shift:
        moved = positions + jnp.where(mask, displacements, 0)
    elif any(shift is built_in_shift for _, built_in_shift in tuple(_PERIODIC_CACHE.values())):
        moved = jax.vmap(shift)(jnp.where(mask, positions, 0), jnp.where(mask, displacements, 0))
    else:

        def move(position, displacement, move_cell):
            output = jax.eval_shape(shift, position, displacement)
            any_moves, operands = _live_operands(move_cell, (position, displacement))
            return jax.lax.cond(
                any_moves,
                lambda args: shift(*args),
                lambda _: jnp.zeros(output.shape, output.dtype),
                operands,
            )

        moved = jax.vmap(move)(positions, displacements, selected)
    return jnp.where(mask, moved, positions)


def _callable_descriptor(function):
    """Return a diagnostic callable identity when it is stable enough to report."""
    module = getattr(function, '__module__', None)
    qualname = getattr(function, '__qualname__', None)
    if not isinstance(module, str) or not isinstance(qualname, str):
        return None
    if '<locals>' in qualname or '<lambda>' in qualname:
        return None
    return f'{module}:{qualname}'


def _space_descriptor(space):
    """Describe a built-in space by callable identity, or a custom space diagnostically."""
    try:
        displacement, shift = space
    except (TypeError, ValueError) as error:
        raise TypeError('space must be a (displacement, shift) pair') from error
    if displacement is _free_displacement and shift is _free_shift:
        return {'kind': 'free'}
    key = _periodic_box_key(displacement, shift)
    if key is not None:
        size, dtype = key
        return {
            'kind': 'periodic',
            'box': size if isinstance(size, float) else list(size),
            'box_dtype': dtype,
        }
    return {
        'kind': 'custom',
        'displacement': _callable_descriptor(displacement),
        'shift': _callable_descriptor(shift),
    }


def _space_from_descriptor(descriptor, *, space=None):
    """Recreate a saved built-in space or validate a caller-supplied replacement space."""
    if not isinstance(descriptor, dict) or not isinstance(descriptor.get('kind'), str):
        raise ValueError('space descriptor must be an object with a kind')
    kind = descriptor['kind']
    if kind == 'free':
        expected = free_space()
    elif kind == 'periodic':
        box = descriptor.get('box')
        if not isinstance(box, (int, float, list)) or isinstance(box, bool):
            raise ValueError('periodic space descriptor has an invalid box')
        if isinstance(box, list) and (
            not box
            or any(not isinstance(value, (int, float)) or isinstance(value, bool) for value in box)
        ):
            raise ValueError('periodic space descriptor has an invalid box')
        box_dtype = descriptor.get('box_dtype')
        if not isinstance(box_dtype, str):
            raise ValueError('periodic space descriptor has an invalid box dtype')
        try:
            saved_dtype = jnp.dtype(box_dtype)
        except TypeError as error:
            raise ValueError('periodic space descriptor has an invalid box dtype') from error
        if not jnp.issubdtype(saved_dtype, jnp.floating):
            raise ValueError('periodic space descriptor box dtype must be floating')
        current_dtype = jnp.result_type(float)
        if current_dtype != saved_dtype:
            raise ValueError(
                f'periodic box dtype {saved_dtype.str!r} cannot be reconstructed exactly; '
                'enable the required JAX dtype support'
            )
        expected = periodic(box)
    elif kind == 'custom':
        if space is None:
            raise ValueError('custom saved space requires an explicit space=(displacement, shift)')
        supplied = _space_descriptor(space)
        for name in ('displacement', 'shift'):
            saved_name = descriptor.get(name)
            if saved_name is not None and supplied.get(name) != saved_name:
                raise ValueError(f'custom supplied space has a different {name} callable')
        return space
    else:
        raise ValueError(f'unsupported space descriptor kind {kind!r}')

    if space is None:
        return expected
    if _space_descriptor(space) != descriptor:
        raise ValueError('supplied space does not match the saved built-in space descriptor')
    return space


def pairwise_displacements(positions, displacement):
    """(N, N, dim) array with ``[i, j] = displacement(positions[i], positions[j])``.

    The fundamental pairwise geometry primitive; distances are ``safe_norm(disp, axis=-1)`` at the
    call site (some steps want only displacements, some only distances).

    Args:
        positions: Cell positions of shape ``(N, dim)``.
        displacement: Binary displacement function supplied by the state's space.

    Returns:
        Pairwise displacement vectors of shape ``(N, N, dim)``.
    """
    return jax.vmap(lambda ri: jax.vmap(lambda rj: displacement(ri, rj))(positions))(positions)


def neighbor_sum(pair_values, alive):
    """Reduce a per-pair tensor over sources: ``sum_j pair_values[i, j]`` over alive ``j != i``.

    ``pair_values`` has shape ``(N, N, *rest)`` and the result is ``(N, *rest)``. A **dense
    reduction combinator** that keeps custom pairwise layers short with uniform alive/self masking.
    It consumes a materialized dense N x N tensor, so use ``neighbor_indices`` and
    ``neighbor_reduce`` instead for short-range interactions.

    Args:
        pair_values: Per-pair values of shape ``(N, N, *rest)``.
        alive: Boolean liveness mask of shape ``(N,)``.

    Returns:
        Per-cell sums of shape ``(N, *rest)``, excluding self and dead-cell pairs.
    """
    a = alive.astype(pair_values.dtype)
    n = a.shape[0]
    m = jnp.outer(a, a) * (1.0 - jnp.eye(n, dtype=pair_values.dtype))
    m = m.reshape(m.shape + (1,) * (pair_values.ndim - 2))
    return jnp.sum(pair_values * m, axis=1)


def _neighbor_indices(positions, state, config, skin=None):
    box = None
    if (state.displacement, state.shift) != free_space():
        key = _periodic_box_key(state.displacement, state.shift)
        if key is None:
            raise ValueError('Neighbor lists require free_space() or periodic(box)')
        box = key[0]
    radius = config.r_cutoff
    if skin is not None:
        # Mechanics filters the candidates again at the physical cutoff. Allow
        # for rounding in that cutoff and in motion across periodic seams.
        radius += skin
        eps = float(jnp.finfo(positions.dtype).eps)
        radius_eps = float(jnp.finfo(jnp.result_type(state.radius, 1.0)).eps)
        margin = max(eps, radius_eps) * radius
        if skin and box is not None:
            margin += eps * float(np.max(box))
        radius += 8 * margin
    return _build(positions, state.alive, state.displacement, box, config, radius)


def neighbor_indices(state, config: NeighborConfig):
    """Find live, non-self neighbors strictly within the configured cutoff.

    Squared distances are compared in the coordinate dtype.

    Args:
        state: State using free space or a periodic box in one to three dimensions.
        config: Search settings. This single-use list excludes the relaxation skin.

    Returns:
        Integer array of shape ``(N, max_neighbors)`` padded with sentinel N.
        Exceeding either capacity raises an error, including under JIT.
    """
    return _neighbor_indices(state.position, state, config)


def neighbor_displacements(positions, displacement, idx):
    """Compute directed displacements for neighbor indices, returning zero at padding.

    Args:
        positions: Cell coordinates of shape ``(N, d)``.
        displacement: Built-in space displacement function.
        idx: Padded indices from ``neighbor_indices``.

    Returns:
        Array of shape ``(N, K, d)`` in the same convention as ``pairwise_displacements``.
    """
    rows = jnp.arange(len(positions))[:, None]
    return displacement(positions[:, None], positions[jnp.where(idx == len(positions), rows, idx)])


def neighbor_reduce(pair_values, idx):
    """Sum directed pair values over the neighbor axis, ignoring padded entries.

    Args:
        pair_values: Finite values of shape ``(N, K, *rest)``.
        idx: Padded indices from ``neighbor_indices``.

    Returns:
        Array of shape ``(N, *rest)``.
    """
    valid = (idx != len(idx)).reshape((*idx.shape, *((1,) * (pair_values.ndim - 2))))
    return jnp.sum(jnp.where(valid, pair_values, 0), axis=1)
