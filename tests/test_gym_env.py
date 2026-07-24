"""
Tests for the Gymnasium wrapper itself. These require gymnasium (and
implicitly validate the observation/action space contracts that
Stable-Baselines3 relies on) — kept separate from test_snake_game.py so
CI can run the fast, dependency-light game logic tests on every push,
and these heavier ones on demand.

Run with:
    pip install -r requirements.txt
    pytest tests/test_gym_env.py -v
"""

import numpy as np
import gymnasium as gym
import snake_env  # noqa: F401


def test_env_registered_and_creatable():
    env = gym.make("Snake-v0", grid_size=10, obs_mode="mlp")
    assert env is not None


def test_reset_returns_valid_observation():
    env = gym.make("Snake-v0", grid_size=10, obs_mode="mlp")
    obs, info = env.reset()
    assert env.observation_space.contains(obs)
    assert "score" in info


def test_step_returns_five_tuple():
    env = gym.make("Snake-v0", grid_size=10, obs_mode="mlp")
    env.reset()
    action = env.action_space.sample()
    result = env.step(action)
    assert len(result) == 5
    obs, reward, terminated, truncated, info = result
    assert env.observation_space.contains(obs)
    assert isinstance(reward, (int, float))
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)


def test_cnn_obs_mode_shape():
    env = gym.make("Snake-v0", grid_size=10, obs_mode="cnn")
    obs, info = env.reset()
    assert obs.shape == (10, 10, 3)
    assert obs.dtype == np.uint8


def test_action_space_is_discrete_4():
    env = gym.make("Snake-v0", grid_size=10, obs_mode="mlp")
    assert env.action_space.n == 4


def test_episode_eventually_terminates_with_random_actions():
    env = gym.make("Snake-v0", grid_size=8, obs_mode="mlp")
    env.reset()
    terminated = truncated = False
    steps = 0
    while not (terminated or truncated) and steps < 5000:
        action = env.action_space.sample()
        _, _, terminated, truncated, _ = env.step(action)
        steps += 1
    assert terminated or truncated
