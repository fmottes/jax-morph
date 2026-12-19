"""Mechanical relaxation: converged FIRE with implicit-diff equilibrium sensitivities.

``relax_equilibrium`` runs FIRE to a genuine force tolerance and differentiates the *equilibrium*
(not the solver path) by the implicit function theorem on a projected physical subspace.
``MechanicalRelaxation`` wraps it as a quasistatic step that consumes any ``Potential``.
"""

import math
from dataclasses import dataclass
from functools import partial
from numbers import Integral, Real

import equinox as eqx
import jax
import jax.numpy as jnp
from jax.scipy.sparse.linalg import cg

from ...core.ad_utils import safe_norm
from ...core.geometry import _periodic_box_key, _shift_selected, pairwise_displacements
from ...core.state import POSITION, StateFieldSpec
from ...core.step import SimulationStep, StepType
from .potentials import NoForce, PairwisePotential, Potential, _mechanical_reads

__all__ = ['relax_equilibrium', 'MechanicalRelaxation', 'RelaxationOptions']

_FORCE_RESIDUAL = StateFieldSpec('force_residual', scope='global', default=-1.0, heritable=False)


@dataclass(frozen=True, kw_only=True)
class RelaxationOptions:
    """Static FIRE and conjugate-gradient solver settings.

    Attributes:
        dt_start: Initial FIRE time step before adaptation.
        dt_max: Upper bound on the FIRE time step.
        alpha_start: Initial FIRE velocity mixing fraction.
        cg_tol: Relative tolerance of the implicit adjoint solve.
        cg_maxiter: Maximum iterations of the implicit adjoint solve.
    """

    dt_start: float = 0.01
    dt_max: float = 0.1
    alpha_start: float = 0.1
    cg_tol: float = 1e-5
    cg_maxiter: int = 500

    def __post_init__(self):
        """Check static options before entering a traced solve."""
        for name in ('dt_start', 'dt_max', 'alpha_start', 'cg_tol'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                raise ValueError(f'{name} must be a finite real scalar')
            object.__setattr__(self, name, float(value))
        if not 0 < self.dt_start <= self.dt_max:
            raise ValueError('FIRE requires 0 < dt_start <= dt_max')
        if not 0 <= self.alpha_start <= 1:
            raise ValueError('alpha_start must be between 0 and 1')
        if self.cg_tol <= 0:
            raise ValueError('cg_tol must be positive')
        if (
            isinstance(self.cg_maxiter, bool)
            or not isinstance(self.cg_maxiter, Integral)
            or self.cg_maxiter < 1
        ):
            raise ValueError('cg_maxiter must be a positive integer')
        object.__setattr__(self, 'cg_maxiter', int(self.cg_maxiter))


_DEFAULT_OPTIONS = RelaxationOptions()


def _fire_to_tol(
    potential,
    state,
    max_steps,
    f_tol,
    *,
    return_residual,
    options,
    n_min=5,
    f_inc=1.1,
    f_dec=0.5,
    f_alpha=0.99,
):
    """Run FIRE up to the force tolerance and optionally report the final residual."""
    dt_start, dt_max = options.dt_start, options.dt_max
    alpha_start = options.alpha_start
    grad_fn = jax.grad(lambda x: potential.total_energy(x, state))

    def body(c):
        x, v, f, dt, alpha, n_pos, i = c
        uphill = jnp.vdot(f, v) <= 0.0
        n_pos = jnp.where(uphill, 0, n_pos + 1)
        can_inc = (~uphill) & (n_pos > n_min)
        dt = jnp.where(uphill, dt * f_dec, jnp.where(can_inc, jnp.minimum(dt * f_inc, dt_max), dt))
        alpha = jnp.where(uphill, alpha_start, jnp.where(can_inc, alpha * f_alpha, alpha))
        v = jnp.where(uphill, jnp.zeros_like(v), v) + dt * f
        fnorm = jnp.sqrt(jnp.sum(f * f)) + 1e-30
        v = (1.0 - alpha) * v + alpha * (f / fnorm) * jnp.sqrt(jnp.sum(v * v))
        x = _shift_selected(state.shift, x, dt * v, state.alive)
        return (x, v, -grad_fn(x), dt, alpha, n_pos, i + 1)

    def cond(c):
        f, i = c[2], c[6]
        return (i < max_steps) & (jnp.max(jnp.abs(f)) > f_tol)

    # Carry the force through the loop so the O(N^2) gradient is evaluated once per FIRE step: body
    # computes it at the new position for the next iteration, and cond tests that carried force.
    # (Recomputing the gradient inside cond would double the force evaluations per step.)
    x0 = state.position
    init = (x0, jnp.zeros_like(x0), -grad_fn(x0), dt_start, alpha_start, 0, 0)
    positions, _, force, _, _, _, _ = jax.lax.while_loop(cond, body, init)
    residual = jnp.max(jnp.abs(force)) if return_residual else None
    return positions, residual


def _group_sum(values, groups):
    """Sum over the whole system or broadcast component sums back to their cells."""
    if groups is None:
        return jnp.sum(values, axis=0, keepdims=True)
    return jax.ops.segment_sum(values, groups, num_segments=values.shape[0])[groups]


def _rigid_body_modes(x_star, alive, *, include_rotations=True, rotation_axes=None, groups=None):
    """Build an orthonormal basis of translations and permitted rotations.

    Rotations are built about the centroid of the alive cells. A degenerate mode is a zero vector.
    When supplied, ``rotation_axes`` permits rotations in planes spanned by two eligible axes for
    each cell's component. Each basis array can hold one independent mode per component.
    Dead-cell DOFs are handled separately by masking in ``_project``.
    """
    a = alive.astype(x_star.dtype)[:, None]  # (N, 1)
    d = x_star.shape[1]
    modes = [jnp.zeros_like(x_star).at[:, c].set(1.0) * a for c in range(d)]  # translations
    if include_rotations:
        n_alive = jnp.maximum(_group_sum(a, groups), 1.0)
        centered = (x_star - _group_sum(x_star * a, groups) / n_alive) * a
        for p in range(d):  # one infinitesimal generator per coordinate plane
            for q in range(p + 1, d):
                w = (
                    jnp.zeros_like(x_star)
                    .at[:, p]
                    .set(-centered[:, q])
                    .at[:, q]
                    .set(centered[:, p])
                )
                if rotation_axes is not None:
                    valid = rotation_axes[:, p] & rotation_axes[:, q]
                    w = jnp.where(valid[:, None], w, 0.0)
                modes.append(w * a)
    basis = []  # Gram-Schmidt with safe normalization (a degenerate mode becomes exactly zero)
    for m in modes:
        for e in basis:
            m = m - _group_sum(jnp.sum(m * e, axis=-1, keepdims=True), groups) * e
        sq = _group_sum(jnp.sum(m * m, axis=-1, keepdims=True), groups)
        keep = sq > 1e-20
        basis.append(jnp.where(keep, m / jnp.sqrt(jnp.where(keep, sq, 1.0)), 0.0))
    return basis


def _force_bearing_pairs(potential, state, distances):
    """Find live pairs that contribute a radial force or stiffness at this configuration."""
    radial_slope = jax.grad(potential.pair_energy, argnums=0)

    def radial_derivatives(distance, *params):
        return jax.jvp(lambda r: radial_slope(r, *params), (distance,), (jnp.ones_like(distance),))

    slope, stiffness = jax.vmap(jax.vmap(radial_derivatives))(
        distances, *potential.pair_params(state)
    )
    # The energy uses half the sum of both directions. Opposite terms can cancel exactly.
    active = ((slope + slope.T) != 0) | ((stiffness + stiffness.T) != 0)
    live_pairs = state.alive[:, None] & state.alive[None, :]
    return active & live_pairs & ~jnp.eye(distances.shape[0], dtype=bool)


def _unwrap_periodic_components(alive, active, image_difference):
    """Traverse each interaction component once, assigning integer periodic images."""
    n_cells, _, n_space_dim = image_difference.shape
    groups = jnp.full((n_cells,), -1, dtype=jnp.int32)
    images = jnp.zeros((n_cells, n_space_dim), dtype=jnp.int32)
    processed = ~alive

    def remaining(carry):
        _, _, processed = carry
        return jnp.any(~processed)

    def visit(carry):
        groups, images, processed = carry
        queued = (groups >= 0) & ~processed
        current = jnp.argmax(jnp.where(jnp.any(queued), queued, ~processed)).astype(groups.dtype)
        group = jnp.where(groups[current] >= 0, groups[current], current)
        new = active[current] & (groups < 0)
        groups = jnp.where(new, group, groups).at[current].set(group)
        images = jnp.where(new[:, None], images[current] - image_difference[current], images)
        return groups, images, processed.at[current].set(True)

    groups, images, _ = jax.lax.while_loop(remaining, visit, (groups, images, processed))
    return jnp.maximum(groups, 0), images


def _winding_frame(winding, box, groups):
    """Find the coordinate directions orthogonal to a component's winding vectors."""
    n_cells, _, n_space_dim = winding.shape
    if n_space_dim < 3:
        # A 2D rotation needs both axes, so any nonzero winding excludes it.
        winds = jnp.any(winding != 0, axis=(1, 2))
        available = _group_sum(winds.astype(jnp.int32), groups) == 0
        return None, jnp.broadcast_to(available[:, None], (n_cells, n_space_dim))

    dtype = jnp.result_type(box, jnp.float32)
    displacement = winding.astype(dtype) * box
    scale = jnp.max(jnp.abs(displacement), axis=-1, keepdims=True)
    direction = displacement / jnp.where(scale > 0, scale, 1.0)
    gram = jnp.einsum('ijd,ije->ide', direction, direction)
    gram = jax.ops.segment_sum(gram, groups, num_segments=n_cells)
    _, frames = jnp.linalg.eigh(jax.lax.stop_gradient(gram))
    frame = frames[groups]

    # Check the directions against the edges themselves. A small Gram eigenvalue alone can
    # hide a second winding direction because it squares the angular separation.
    alignment = jnp.einsum('ijd,idk->ijk', direction, frame)
    tolerance = 8 * n_space_dim * jnp.finfo(dtype).eps
    constrained = jnp.any(jnp.abs(alignment) > tolerance, axis=1)
    available = _group_sum(constrained.astype(jnp.int32), groups) == 0
    return frame, available


def _equilibrium_modes(potential, state, positions):
    """Find rigid-body modes in free space or in periodic interaction components."""
    alive = state.alive
    periodic_key = _periodic_box_key(state.displacement, state.shift)
    if periodic_key is None:
        return _rigid_body_modes(positions, alive), None
    if type(potential).total_energy is not PairwisePotential.total_energy:
        return _rigid_body_modes(positions, alive, include_rotations=False), None

    displacement = pairwise_displacements(positions, state.displacement)
    active = _force_bearing_pairs(potential, state, safe_norm(displacement))
    box, _ = periodic_key
    box = jnp.asarray(box, dtype=displacement.dtype)
    raw = positions[:, None, :] - positions[None, :, :]
    image_difference = jnp.round((displacement - raw) / box).astype(jnp.int32)
    groups, images = _unwrap_periodic_components(alive, active, image_difference)
    chart = (
        positions - positions[groups] + images.astype(positions.dtype) * box.astype(positions.dtype)
    )

    # A rotation preserves the interacting distances if it fixes all winding vectors.
    winding = images[:, None, :] - images[None, :, :] - image_difference
    winding = jnp.where(active[..., None], winding, 0)
    frame, rotation_axes = _winding_frame(winding, box, groups)
    if frame is not None:
        frame = frame.astype(positions.dtype)
        chart = jnp.einsum('ijk,ij->ik', frame, chart)
    basis = _rigid_body_modes(chart, alive, rotation_axes=rotation_axes, groups=groups)
    if frame is not None:
        basis = [jnp.einsum('ijk,ik->ij', frame, mode) for mode in basis]
    return basis, groups


def _project(v, alive, basis, groups=None):
    """Remove dead-cell DOFs and the rigid-body ``basis`` modes from a position cotangent.

    Zeroes dead cells (their positions do not enter the energy) and subtracts the component of ``v``
    along each orthonormal rigid-body mode, leaving only the physical (deformation) subspace on which
    the adjoint solve is well-posed. A zero mode in ``basis`` (a degenerate rotation) is a no-op.
    """
    v = v * alive.astype(v.dtype)[:, None]
    for e in basis:
        v = v - _group_sum(jnp.sum(v * e, axis=-1, keepdims=True), groups) * e
    return v


def _grad_x(potential, state, x):
    """Position gradient ``grad_x U`` at fixed params/state (its root is the equilibrium x*)."""
    return jax.grad(lambda xx: potential.total_energy(xx, state))(x)


# The differentiable argument is the single pytree ``params = (potential, state)`` (its float leaves
# are traced, its bool/callable leaves are not); the solver options are nondiff Python scalars.
# This keeps ``jax.custom_vjp`` valid under
# ``eqx.filter_jit``: ``nondiff_argnums`` must be hashable, which a state carrying array leaves (e.g.
# the ``alive`` mask) is not - so the state rides in the differentiable pytree, not there.
@partial(jax.custom_vjp, nondiff_argnums=(1, 2, 3, 4, 5))
def _relax_impl(params, max_steps, f_tol, ridge, return_residual, options):
    return _fire_to_tol(*params, max_steps, f_tol, return_residual=return_residual, options=options)


def _relax_fwd(params, max_steps, f_tol, ridge, return_residual, options):
    x_star, residual = _fire_to_tol(
        *params, max_steps, f_tol, return_residual=return_residual, options=options
    )
    return (x_star, residual), (params, x_star)


def _relax_bwd(max_steps, f_tol, ridge, return_residual, options, res, cotangents):
    params, x_star = res
    g, _ = cotangents
    potential, state = params
    alive = state.alive

    basis, groups = _equilibrium_modes(potential, state, x_star)
    project = lambda v: _project(v, alive, basis, groups)
    hess = lambda v: jax.jvp(lambda x: _grad_x(*params, x), (x_star,), (v,))[1]

    def op(v):
        vp = project(v)
        # Identity on the projected-out modes prevents roundoff from driving CG into a nullspace.
        return project(hess(vp)) + ridge * vp + (v - vp)

    u, _ = cg(op, project(g), tol=options.cg_tol, maxiter=options.cg_maxiter)
    u = project(u)

    # dL/dparams = -u^T d(grad_x U)/dparams = the vjp of grad_x U wrt params applied to -u. Since
    # params is (potential, state), this returns cotangents for BOTH the potential's parameters and
    # the incoming state (radii -> sigma, ...); non-float leaves (alive, callables) get float0.
    _, vjp_params = jax.vjp(lambda p: _grad_x(*p, x_star), params)
    (g_params,) = vjp_params(-u)
    return (g_params,)


_relax_impl.defvjp(_relax_fwd, _relax_bwd)


def _validate_relax_options(max_steps, f_tol, ridge, solver_options):
    """Validate before tracing and convert numeric scalars to checkpoint-compatible types."""
    if isinstance(max_steps, bool) or not isinstance(max_steps, Integral):
        raise TypeError('max_steps must be an integer')
    if max_steps < 0:
        raise ValueError('max_steps must be nonnegative')
    if not isinstance(solver_options, RelaxationOptions):
        raise TypeError('solver_options must be a RelaxationOptions instance.')

    def nonnegative(name, value):
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f'{name} must be a real scalar set as a static solver option.')
        if not math.isfinite(value) or value < 0:
            raise ValueError(f'{name} must be finite and nonnegative')
        # Ordinary checkpoint leaves distinguish Python integers from floats.
        return int(value) if isinstance(value, Integral) else float(value)

    return int(max_steps), nonnegative('f_tol', f_tol), nonnegative('ridge', ridge)


def relax_equilibrium(
    potential,
    state,
    *,
    max_steps=500,
    f_tol=1e-3,
    ridge=1e-6,
    return_residual: bool = False,
    solver_options: RelaxationOptions = _DEFAULT_OPTIONS,
):
    """Relax positions to mechanical equilibrium, with implicit-diff (not solver-path) gradients.

    The forward runs FIRE to a genuine force tolerance ``|grad U| <= f_tol``. The backward is the
    implicit-function-theorem sensitivity of that equilibrium. It projects out dead-cell DOFs and
    global translations, and the rotational modes described by ``MechanicalRelaxation``. A tiny
    ``ridge`` regularizes residual near-zero soft modes. Differentiates w.r.t. both the potential's
    parameters and the incoming ``state`` (radii -> sigma, ...).

    If FIRE reaches ``max_steps``, it returns the last iterate silently. Request the residual to check
    convergence. A residual at or below ``f_tol`` indicates convergence. Otherwise the implicit
    gradient may be inaccurate.

    Pass ``potential=None`` for ``NoForce``, whose every configuration is already an equilibrium, so
    the positions are returned unchanged with zero gradient (matching ``MechanicalRelaxation``).

    Args:
        potential: Interaction potential, or None for `NoForce`.
        state: Input state whose positions provide the FIRE initial condition.
        max_steps: Static maximum number of FIRE iterations. Defaults to 500.
        f_tol: Static real scalar for the maximum absolute force tolerated at convergence.
            Defaults to 1e-3.
        ridge: Static real scalar regularizing residual soft modes in the implicit adjoint.
            Defaults to 1e-6.
        return_residual: Also return the maximum absolute force component at the returned
            positions, as a scalar diagnostic without a gradient. Defaults to False.
        solver_options: FIRE time steps, mixing and adjoint CG settings.

    Returns:
        Relaxed position array with shape ``(capacity, n_space_dim)``. If ``return_residual`` is
        True, returns a pair of the position array and the scalar residual.

    Raises:
        TypeError: If a solver setting or flag has an unsupported type.
        ValueError: If the iteration limit, tolerance or regularization is negative or nonfinite.
    """
    max_steps, f_tol, ridge = _validate_relax_options(max_steps, f_tol, ridge, solver_options)
    if type(return_residual) is not bool:
        raise TypeError('return_residual must be a Python bool.')
    if state.n_cells == 0 or potential is None or type(potential) is NoForce:
        positions = jax.lax.stop_gradient(state.position)
        return (positions, jnp.zeros((), dtype=positions.dtype)) if return_residual else positions
    positions, residual = _relax_impl(
        (potential, state), max_steps, f_tol, ridge, return_residual, solver_options
    )
    return (positions, jax.lax.stop_gradient(residual)) if return_residual else positions


class MechanicalRelaxation(SimulationStep):
    r"""Quasistatic step: relax positions to mechanical equilibrium under ``potential`` each step.

    Each step drives positions to a force balance $\nabla_x U = 0$ with FIRE and differentiates that
    equilibrium by the implicit function theorem, not the solver path.

    The adjoint projects out dead-cell degrees of freedom and global translations. It also projects
    out global rotations in free space. In the built-in periodic geometry with a distance-based pair
    potential, each interacting component has its own translation and rotation modes. An interaction
    edge has nonzero net radial force or stiffness at the solved positions. Rotational modes act
    in planes orthogonal to the component's winding vectors, where the interacting distances are
    invariant under rotation.

    Enable ``record_force_residual`` to check convergence after a rollout. The global scalar
    ``force_residual`` records the final maximum absolute force component from this step's solve.
    A value at or below ``f_tol`` indicates convergence. Freshly initialized states use -1 until
    the first solve, so skip the initial frame when checking a history.

    Attributes:
        potential: Interaction potential defining the equilibrium.
        max_steps: Static maximum number of FIRE iterations. Defaults to 500.
        f_tol: Maximum absolute force tolerated at convergence. Defaults to 1e-3.
        ridge: Regularization for residual soft modes in the implicit adjoint. Defaults to 1e-6.
        record_force_residual: Include the scalar force residual in the state. Defaults to False.
        solver_options: FIRE time steps, mixing and adjoint CG settings.
    """

    step_type = StepType.QUASISTATIC
    potential: Potential  # any Potential (its total_energy defines the equilibrium)
    max_steps: int = eqx.field(static=True)  # loop bound -> static
    f_tol: float  # plain numeric fields
    ridge: float
    record_force_residual: bool = eqx.field(static=True)
    solver_options: RelaxationOptions = eqx.field(
        static=True, default=_DEFAULT_OPTIONS, kw_only=True
    )

    def __init__(
        self,
        potential,
        *,
        max_steps=500,
        f_tol=1e-3,
        ridge=1e-6,
        record_force_residual=False,
        solver_options: RelaxationOptions = _DEFAULT_OPTIONS,
    ):
        """Build the step from a potential and the FIRE / adjoint tolerances.

        Pass ``potential=None`` for ``NoForce``, whose every configuration is already an equilibrium,
        so relaxation passes positions through unchanged with zero gradient.

        Args:
            potential: Interaction potential, or None for `NoForce`.
            max_steps: Static maximum number of FIRE iterations. Defaults to 500.
            f_tol: Static real scalar for the maximum absolute force tolerated at convergence.
                Defaults to 1e-3.
            ridge: Static real scalar regularizing residual soft modes in the implicit adjoint.
                Defaults to 1e-6.
            record_force_residual: Include the scalar force residual in the state. Defaults to False.
            solver_options: FIRE time steps, mixing and adjoint CG settings.

        Raises:
            TypeError: If a solver setting or flag has an unsupported type.
            ValueError: If the iteration limit, tolerance or regularization is negative or nonfinite.
        """
        max_steps, f_tol, ridge = _validate_relax_options(max_steps, f_tol, ridge, solver_options)
        if type(record_force_residual) is not bool:
            raise TypeError('record_force_residual must be a Python bool.')
        self.potential = potential if potential is not None else NoForce()
        self.max_steps = max_steps
        self.f_tol = f_tol
        self.ridge = ridge
        self.record_force_residual = record_force_residual
        self.solver_options = solver_options

    def state_reads(self):
        """Read cell geometry, the live-cell mask and potential inputs."""
        return _mechanical_reads(self.potential)

    def state_writes(self):
        """Write the relaxed positions and the optional force residual."""
        return (POSITION, _FORCE_RESIDUAL) if self.record_force_residual else (POSITION,)

    def __call__(self, state, *, dt, key):
        """Return state with positions relaxed to mechanical equilibrium.

        Args:
            state: Input state with positions of shape ``(capacity, n_space_dim)``.
            dt: Unused macro-step duration.
            key: Unused JAX PRNG key.

        Returns:
            State with relaxed positions and, if enabled, the scalar force residual.
        """
        result = relax_equilibrium(
            self.potential,
            state,
            max_steps=self.max_steps,
            f_tol=self.f_tol,
            ridge=self.ridge,
            return_residual=self.record_force_residual,
            solver_options=self.solver_options,
        )
        if self.record_force_residual:
            positions, residual = result
            return state.update(
                position=positions, force_residual=residual.astype(state.force_residual.dtype)
            )
        return state.set('position', result)
