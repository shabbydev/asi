import chex
import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

from alberta_framework.streams.synthetic import RandomWalkState, RandomWalkStream
from alberta_framework.core.types import TimeStep


def test_initialization_with_default_parameters():
    stream = RandomWalkStream(feature_dim=10)

    assert stream.feature_dim == 10
    assert stream._drift_rate == 0.001
    assert stream._noise_std == 0.1
    assert stream._feature_std == 1.0


def test_initialization_with_custom_parameters():
    stream = RandomWalkStream(feature_dim=7, drift_rate=0.25, noise_std=0.5, feature_std=2.0)

    assert stream.feature_dim == 7
    assert stream._drift_rate == pytest.approx(0.25)
    assert stream._noise_std == pytest.approx(0.5)
    assert stream._feature_std == pytest.approx(2.0)


@pytest.mark.parametrize("feature_dim", [1, 4, 16])
def test_feature_dim_property(feature_dim):
    stream = RandomWalkStream(feature_dim=feature_dim)

    assert stream.feature_dim == feature_dim


def test_init_returns_random_walk_state_with_correct_shapes():
    stream = RandomWalkStream(feature_dim=6)
    state = stream.init(jr.PRNGKey(0))

    assert isinstance(state, RandomWalkState)
    chex.assert_shape(state.true_weights, (6,))
    chex.assert_type(state.true_weights, float)


def test_step_returns_timestep_with_correct_shapes():
    stream = RandomWalkStream(feature_dim=5)
    state = stream.init(jr.PRNGKey(1))

    timestep, new_state = stream.step(state, jnp.array(0))

    assert isinstance(timestep, TimeStep)
    chex.assert_shape(timestep.observation, (5,))
    chex.assert_shape(timestep.target, (1,))
    chex.assert_type(timestep.observation, float)
    chex.assert_type(timestep.target, float)
    assert isinstance(new_state, RandomWalkState)


def test_step_updates_weights_when_drift_is_positive():
    stream = RandomWalkStream(feature_dim=8, drift_rate=0.5)
    state = stream.init(jr.PRNGKey(2))

    _, new_state = stream.step(state, jnp.array(0))

    assert not bool(jnp.allclose(new_state.true_weights, state.true_weights))


def test_multiple_steps_produce_different_observations():
    stream = RandomWalkStream(feature_dim=8)
    state = stream.init(jr.PRNGKey(3))

    _, state = stream.step(state, jnp.array(0))
    timestep1, state = stream.step(state, jnp.array(1))
    timestep2, _ = stream.step(state, jnp.array(2))

    assert not bool(jnp.array_equal(timestep1.observation, timestep2.observation))


def test_zero_drift_rate_keeps_weights_constant():
    stream = RandomWalkStream(feature_dim=8, drift_rate=0.0, noise_std=1.0)
    initial_state = stream.init(jr.PRNGKey(4))

    _, state = stream.step(initial_state, jnp.array(0))
    chex.assert_trees_all_close(state.true_weights, initial_state.true_weights)

    _, next_state = stream.step(state, jnp.array(1))
    chex.assert_trees_all_close(next_state.true_weights, initial_state.true_weights)


def test_multiple_steps_with_lax_scan():
    stream = RandomWalkStream(feature_dim=6, drift_rate=0.1)
    initial_state = stream.init(jr.PRNGKey(5))

    def scan_step(state, idx):
        timestep, next_state = stream.step(state, idx)
        return next_state, (timestep.observation, timestep.target)

    final_state, (observations, targets) = jax.lax.scan(
        scan_step,
        initial_state,
        xs=None,
        length=10,
    )

    assert isinstance(final_state, RandomWalkState)
    chex.assert_shape(final_state.true_weights, (6,))
    chex.assert_shape(observations, (10, 6))
    chex.assert_shape(targets, (10, 1))
    assert not bool(jnp.array_equal(observations[0], observations[-1]))