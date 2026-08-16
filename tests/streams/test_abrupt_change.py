import chex
import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

from alberta_framework.streams.synthetic import AbruptChangeState, AbruptChangeStream
from alberta_framework.core.types import TimeStep


def test_initialization_with_default_parameters():
    stream = AbruptChangeStream(feature_dim=10)

    assert stream.feature_dim == 10
    assert stream._change_interval == 1000
    assert stream._noise_std == 0.1
    assert stream._feature_std == 1.0


def test_initialization_with_custom_parameters():
    stream = AbruptChangeStream(feature_dim=7, change_interval=5, noise_std=0.25, feature_std=2.0)

    assert stream.feature_dim == 7
    assert stream._change_interval == 5
    assert stream._noise_std == pytest.approx(0.25)
    assert stream._feature_std == pytest.approx(2.0)


@pytest.mark.parametrize("feature_dim", [1, 4, 16])
def test_feature_dim_property(feature_dim):
    stream = AbruptChangeStream(feature_dim=feature_dim)

    assert stream.feature_dim == feature_dim


def test_init_returns_abrupt_change_state_with_correct_shapes():
    stream = AbruptChangeStream(feature_dim=6)
    state = stream.init(jr.PRNGKey(0))

    assert isinstance(state, AbruptChangeState)
    chex.assert_shape(state.true_weights, (6,))
    chex.assert_shape(state.step_count, ())
    chex.assert_type(state.true_weights, float)
    chex.assert_type(state.step_count, int)
    assert int(state.step_count) == 0


def test_step_returns_timestep_with_correct_shapes():
    stream = AbruptChangeStream(feature_dim=5)
    state = stream.init(jr.PRNGKey(1))

    timestep, new_state = stream.step(state, jnp.array(0))

    assert isinstance(timestep, TimeStep)
    chex.assert_shape(timestep.observation, (5,))
    chex.assert_shape(timestep.target, (1,))
    chex.assert_type(timestep.observation, float)
    chex.assert_type(timestep.target, float)
    assert isinstance(new_state, AbruptChangeState)


def test_step_increments_step_count():
    stream = AbruptChangeStream(feature_dim=4, change_interval=10)
    state = stream.init(jr.PRNGKey(2))

    for expected_count in range(1, 6):
        _, state = stream.step(state, jnp.array(expected_count - 1))
        assert int(state.step_count) == expected_count


def test_weights_change_at_boundary_but_not_before():
    interval = 4
    stream = AbruptChangeStream(feature_dim=8, change_interval=interval)
    initial_state = stream.init(jr.PRNGKey(3))
    state = initial_state

    # Steps 0,1,2,3: step_count goes 0->1->2->3->4, no change until step_count reaches interval
    for i in range(interval):
        _, state = stream.step(state, jnp.array(i))
        chex.assert_trees_all_close(state.true_weights, initial_state.true_weights)
    # After 4 steps, step_count=4
    assert int(state.step_count) == interval

    # Next step (index 4): step_count=4 before step, 4%4==0 -> change!
    _, state = stream.step(state, jnp.array(interval))
    assert int(state.step_count) == interval + 1
    assert not bool(jnp.allclose(state.true_weights, initial_state.true_weights))


def test_multiple_steps_with_lax_scan():
    stream = AbruptChangeStream(feature_dim=6, change_interval=3)
    initial_state = stream.init(jr.PRNGKey(4))

    def scan_step(state, idx):
        timestep, next_state = stream.step(state, idx)
        return next_state, (timestep.observation, timestep.target)

    final_state, (observations, targets) = jax.lax.scan(
        scan_step,
        initial_state,
        xs=jnp.arange(10),
        length=10,
    )

    assert isinstance(final_state, AbruptChangeState)
    assert int(final_state.step_count) == 10
    chex.assert_shape(final_state.true_weights, (6,))
    chex.assert_shape(observations, (10, 6))
    chex.assert_shape(targets, (10, 1))


def test_change_happens_at_exact_intervals():
    interval = 3
    stream = AbruptChangeStream(feature_dim=10, change_interval=interval)
    initial_state = stream.init(jr.PRNGKey(5))

    def scan_step(state, idx):
        timestep, next_state = stream.step(state, idx)
        return next_state, next_state.true_weights

    final_state, weights = jax.lax.scan(
        scan_step,
        initial_state,
        xs=jnp.arange(interval * 3),
        length=interval * 3,
    )

    # Steps 0,1,2: step_count goes 0->1->2->3, no change yet (step_count 1,2,3 not multiples of 3)
    chex.assert_trees_all_close(weights[0], initial_state.true_weights)
    chex.assert_trees_all_close(weights[1], initial_state.true_weights)
    chex.assert_trees_all_close(weights[2], initial_state.true_weights)
    # Step 3: step_count=3 before step, 3%3==0 -> change!
    first_change = weights[3]
    assert not bool(jnp.allclose(first_change, initial_state.true_weights))
    # Steps 4,5: step_count=4,5 before step, not multiples of 3 -> no change
    chex.assert_trees_all_close(weights[4], first_change)
    chex.assert_trees_all_close(weights[5], first_change)
    # Step 6: step_count=6 before step, 6%3==0 -> change!
    second_change = weights[6]
    assert not bool(jnp.allclose(second_change, first_change))
    # Steps 7,8: step_count=7,8 before step, not multiples of 3 -> no change
    chex.assert_trees_all_close(weights[7], second_change)
    chex.assert_trees_all_close(weights[8], second_change)
    assert int(final_state.step_count) == interval * 3