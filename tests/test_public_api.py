import jax_morph as jxm

EXPECTED = {
    '__version__',
    'build_state_from_model',
    'Model',
    'SimulationStep',
    'StochasticStep',
    'StepType',
    'simulate',
    'trajectory_logp',
    'transition_logp',
    'StateFieldSpec',
    'BaseState',
    'check_stochastic_step',
    'save_model',
    'load_model',
    'save_state',
    'load_state',
    'save_trajectory',
    'load_trajectory',
    'TrajectoryRecord',
    'POSITION',
    'RADIUS',
    'CELLTYPE',
    'ALIVE',
    'TIME',
    'ad_utils',
    'geometry',
    'guides',
    'physics',
    'control',
    'viz',
}


def test_public_surface():
    assert set(jxm.__all__) == EXPECTED
    for name in EXPECTED:
        assert hasattr(jxm, name)
    assert hasattr(jxm.physics, 'Morse')
    assert hasattr(jxm.physics, 'SaturatingCellGrowth')
    assert hasattr(jxm.physics, 'Division')
    assert hasattr(jxm.control, 'GeneNetworkConnectionist')
    assert hasattr(jxm.control, 'NeuralODE')
    assert hasattr(jxm.viz, 'draw')
    assert hasattr(jxm.viz, 'animate')
    assert hasattr(jxm.viz, 'plot_timeseries')


def test_import_does_not_require_a_jax_backend():
    import os
    import subprocess
    import sys

    subprocess.run(
        [sys.executable, '-c', 'import jax_morph'],
        env={**os.environ, 'JAX_PLATFORMS': 'unavailable'},
        check=True,
    )


def test_sensing_specs_and_model_summary():
    physics = jxm.physics
    diffusion = physics.FreeScreenedDiffusion(
        n_space_dim=2, n_field_species=2, source_name='source', field_name='signal'
    )
    stress = physics.VirialStress(physics.Morse())
    assert 'STRESS' in physics.__all__ and 'STRESS' in physics.mechanics.__all__
    assert stress.state_writes() == (physics.STRESS,)
    assert jxm.StateFieldSpec('stress', heritable=False) == physics.STRESS
    assert diffusion.source_spec == jxm.StateFieldSpec('source', shape=(2,))
    assert diffusion.field_spec == jxm.StateFieldSpec('signal', shape=(2,), heritable=False)
    model = jxm.Model(
        [physics.Death(score_by_default=False), physics.SaturatingCellGrowth(), diffusion]
    )
    summary = model.summary()
    assert summary.index('quasistatic') < summary.index('dynamic') < summary.index('discrete')
    assert '[2] FreeScreenedDiffusion' in summary and '[0] Death' in summary
    assert 'source' in summary and 'signal' in summary
    assert 'die_eligible' in summary and 'score_by_default=False' in summary


def test_init_cells_and_history_frame():
    import equinox as eqx
    import jax.numpy as jnp
    import numpy as np
    import pytest

    model = jxm.Model([jxm.physics.SaturatingCellGrowth()])
    state_type = jxm.build_state_from_model(model)
    space = jxm.geometry.periodic(3.0)
    state = state_type.init_cells(
        position=[[0.0, 1.0], [1.0, 2.0]],
        capacity=3,
        radius=0.25,
        growth_rate=[0.1, 0.2],
        space=space,
    )
    np.testing.assert_array_equal(state.alive, [True, True, False])
    np.testing.assert_allclose(state.radius, [0.25, 0.25, 0.0])
    np.testing.assert_allclose(state.growth_rate, [0.1, 0.2, 0.0])
    assert state.position.shape == (3, 2)
    history = jxm.simulate(model, state, 2, history=True)
    frame = history.frame(-1)
    assert isinstance(frame, state_type) and frame.shift is space[1] and frame.t == 2.0
    np.testing.assert_array_equal(frame.radius, history.radius[-1])
    np.testing.assert_array_equal(history.frame(0).position, state.position)
    with pytest.raises(ValueError, match='history'):
        state.frame(0)
    with pytest.raises(IndexError):
        history.frame(3)
    with pytest.raises(TypeError, match='integer'):
        history.frame(True)
    selected = eqx.filter_jit(lambda h, i: h.frame(i))(history, jnp.asarray(1))
    np.testing.assert_array_equal(selected.radius, history.radius[1])
    with pytest.raises(ValueError, match='capacity'):
        state_type.init_cells(position=jnp.ones((2, 2)), capacity=1)
    for name in ('alive', 't', 'typo'):
        with pytest.raises(ValueError, match=name):
            state_type.init_cells(position=[[0.0, 0.0]], **{name: 1.0})


def test_relaxation_options_are_public():
    for module in (jxm.physics, jxm.physics.mechanics):
        assert 'RelaxationOptions' in module.__all__
        assert module.RelaxationOptions is jxm.physics.RelaxationOptions


def test_builtin_steps_declare_simulation_and_scoring_inputs():
    p = jxm.physics
    coupling = jxm.StateFieldSpec('adhesion')
    pot = p.Morse(epsilon=coupling)
    geometry = {jxm.POSITION, jxm.RADIUS, jxm.ALIVE}
    for step in (
        p.MechanicalRelaxation(pot),
        p.BrownianDynamics(pot, n_space_dim=2),
        p.ActiveBrownianDynamics2D(pot, n_space_dim=2),
        p.VirialStress(pot),
    ):
        assert geometry | {coupling} <= set(step.state_reads())
    assert jxm.RADIUS not in p.MechanicalRelaxation(None).state_reads()
    diffusion = p.FreeScreenedDiffusion(n_field_species=2, n_space_dim=2)
    assert geometry | {diffusion.source_spec} == set(diffusion.state_reads())
    assert {jxm.ALIVE, p.DEATH_RATE} == set(p.Death().state_reads())
    division = p.Division(n_space_dim=2)
    assert geometry | {jxm.CELLTYPE, p.DIVISION_RATE} <= set(division.state_reads())
    assert 'division_overflow' in {spec.name for spec in division.state_reads()}
    controller = jxm.control.GeneNetworkConnectionist((diffusion.field_spec,), (p.GROWTH_RATE,), 1)
    assert set(controller.state_writes()) <= set(controller.state_reads())


def test_mechanical_reads_deduplicate_shared_couplings():
    p = jxm.physics
    potential = p.Morse(epsilon=jxm.RADIUS, alpha=p.ACTIVE_SPEED)
    step = p.ActiveBrownianDynamics2D(potential, n_space_dim=2)
    assert step.state_reads() == (
        jxm.POSITION,
        jxm.RADIUS,
        jxm.ALIVE,
        p.ACTIVE_SPEED,
        p.ACTIVE_HEADING,
    )
    assert (
        'reads=position, radius, alive, active_speed, active_heading  writes='
        in jxm.Model([step]).summary()
    )


def test_sparse_geometry_is_public():
    for name in ('NeighborConfig', 'neighbor_indices', 'neighbor_displacements', 'neighbor_reduce'):
        assert name in jxm.geometry.__all__
        assert hasattr(jxm.geometry, name)
