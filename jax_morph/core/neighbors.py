"""Static neighbor settings and fixed-size spatial searches for built-in spaces."""

import math
from dataclasses import dataclass
from itertools import product
from numbers import Integral, Real

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np


@dataclass(frozen=True)
class NeighborConfig:
    """Settings for a directed neighbor list with a fixed number of slots per cell.

    Attributes:
        r_cutoff: Absolute search radius. Must cover the potential's full interaction range.
        max_neighbors: Maximum neighbors per cell, including any skin during relaxation.
        dr_threshold: Extra search radius for reusing a list in FIRE. Zero rebuilds every time.
        cell_capacity: Optional hard limit on live entries per spatial bucket.
    """

    r_cutoff: float
    max_neighbors: int
    dr_threshold: float = 0.0
    cell_capacity: int | None = None

    def __post_init__(self):
        """Validate and canonicalize static settings for JIT and serialization."""
        for name in ('r_cutoff', 'dr_threshold'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                raise ValueError(f'{name} must be a finite real number')
            object.__setattr__(self, name, float(value))
        if self.r_cutoff <= 0 or self.dr_threshold < 0:
            raise ValueError('r_cutoff must be positive and dr_threshold nonnegative')
        for name in ('max_neighbors', 'cell_capacity'):
            value = getattr(self, name)
            if name == 'cell_capacity' and value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError(f'{name} must be a positive integer')
            object.__setattr__(self, name, int(value))


def _buckets(x, radius, box):
    """Return the bucket of each point and the distinct buckets in its stencil."""
    n, d = x.shape
    if not 1 <= d <= 3:
        raise ValueError('Neighbor lists require spatial dimension 1, 2, or 3')
    # Rounding in the grid coordinates can put nearby points two bins apart.
    # Widen only the bins, leaving the exact squared-distance test unchanged.
    eps = float(jnp.finfo(x.dtype).eps)
    if box is None:
        # Scaling by a power of two is exact. Cap the widening there so one
        # distant point cannot collapse the whole grid into a few buckets.
        mantissa, exponent = math.frexp(radius)
        width = radius
        if mantissa != 0.5:
            width = jnp.minimum(radius + 4 * eps * jnp.max(jnp.abs(x), axis=0), 2.0**exponent)
        grid = jnp.floor(x / width).astype(jnp.int32)
        offsets = list(product((-1, 0, 1), repeat=d))
        adjacent = grid[:, None] + jnp.asarray(offsets, jnp.int32)
    else:
        lengths = np.broadcast_to(box, (d,))
        width = radius + 4 * eps * lengths
        dims = np.clip(np.floor(lengths / width), 1, 2**30).astype(np.int32)
        lengths = jnp.asarray(lengths, x.dtype)
        grid = jnp.floor(jnp.mod(x, lengths) / (lengths / dims)).astype(jnp.int32) % dims
        offsets = list(product(*(range(m) if m < 3 else (-1, 0, 1) for m in dims)))
        adjacent = (grid[:, None] + jnp.asarray(offsets, jnp.int32)) % dims
        size = math.prod(map(int, dims))
        if size <= 4 * n:
            stride = jnp.asarray(np.cumprod([1, *dims[:-1]]), jnp.int32)
            return grid @ stride, adjacent @ stride, size

    # Bound memory in free space and very large boxes. Repeated stencil hashes must
    # be visited only once. Exact distances below discard unrelated bucket occupants.
    size = 1 << (4 * n - 1).bit_length()
    primes = jnp.asarray([73856093, 19349663, 83492791][:d], jnp.uint32)

    def key(cells):
        # Hash modulo 2**32, then use signed indices for the padding sentinel.
        hashed = jnp.sum(cells.astype(jnp.uint32) * primes, axis=-1, dtype=jnp.uint32)
        return (hashed & jnp.uint32(size - 1)).astype(jnp.int32)

    near = jnp.sort(key(adjacent), axis=1)
    unique = jnp.diff(near, axis=1, prepend=-1) != 0
    return key(grid), jnp.where(unique, near, size), size


def _build(positions, alive, displacement, box, config, radius):
    """Compact exact live neighbors into rows padded with the capacity sentinel."""
    n = len(positions)
    k = config.max_neighbors
    if n == 0:
        return jnp.empty((0, k), jnp.int32)
    x = jax.lax.stop_gradient(jnp.where(alive[:, None], positions, 0))
    bucket, near, size = _buckets(x, radius, box)
    cutoff_sq = jnp.asarray(radius, dtype=x.dtype) ** 2
    bucket = jnp.where(alive, bucket, size)
    order = jnp.argsort(bucket).astype(jnp.int32)
    counts = jnp.bincount(bucket, length=size + 1).astype(jnp.int32).at[size].set(0)
    starts = jnp.cumsum(counts, dtype=jnp.int32) - counts
    # Process a few occupants per bucket at a time, bounding scratch space even
    # for highly uneven bucket sizes. The loop carries only integer topology.
    largest = jnp.max(counts)
    if config.cell_capacity is not None:
        order = eqx.error_if(
            order,
            largest > config.cell_capacity,
            'Neighbor bucket overflow: increase cell_capacity',
        )
    width = min(n, config.cell_capacity or 8, 8)
    rows = jnp.arange(n, dtype=jnp.int32)[:, None]

    def append(block, carry):
        idx, used = carry
        slots = block * width + jnp.arange(width, dtype=jnp.int32)
        occupants = order[jnp.minimum(starts[:, None] + slots, n - 1)]
        table = jnp.where(slots < counts[:, None], occupants, n)
        candidates = table[near].reshape(n, -1)
        valid = alive[:, None] & (candidates != n) & (candidates != rows)
        delta = displacement(x[:, None], x[jnp.where(valid, candidates, rows)])
        valid &= jnp.sum(delta**2, axis=-1) < cutoff_sq
        rank = used + jnp.cumsum(valid, axis=1, dtype=jnp.int32)
        idx = idx.at[rows, jnp.where(valid, rank - 1, k)].set(candidates, mode='drop')
        return idx, rank[:, -1:]

    init = jnp.full((n, k), n, jnp.int32), jnp.zeros((n, 1), jnp.int32)
    idx, used = jax.lax.fori_loop(0, (largest + width - 1) // width, append, init)
    return eqx.error_if(idx, used > k, 'Neighbor list overflow: increase max_neighbors')
