"""
Gymnasium environment wrapper around SnakeGame. Supports two observation
modes so the same environment can train either an MLP policy (compact
11-feature vector) or a CNN policy (grid image) via Stable-Baselines3 —
mirroring the two-agent-variant structure of the reference project this
repo is inspired by (https://github.com/linyiLYi/snake-ai).

Follows the Gymnasium >=0.26 API: reset() -> (obs, info),
step() -> (obs, reward, terminated, truncated, info).
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from snake_env.snake_game import SnakeGame


class SnakeEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 12}

    def __init__(self, grid_size: int = 12, obs_mode: str = "mlp", render_mode: str | None = None):
        super().__init__()
        assert obs_mode in ("mlp", "cnn"), "obs_mode must be 'mlp' or 'cnn'"

        self.grid_size = grid_size
        self.obs_mode = obs_mode
        self.render_mode = render_mode
        self.game = SnakeGame(grid_size=grid_size)
        self._renderer = None

        self.action_space = spaces.Discrete(4)  # Direction.UP/RIGHT/DOWN/LEFT

        if obs_mode == "mlp":
            self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(11,), dtype=np.float32)
        else:
            self.observation_space = spaces.Box(
                low=0, high=255, shape=(grid_size, grid_size, 3), dtype=np.uint8
            )

    def _get_obs(self) -> np.ndarray:
        if self.obs_mode == "mlp":
            return self.game.get_vector_observation()
        return self.game.get_grid_observation()

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self.game.reset(seed=seed)
        obs = self._get_obs()
        info = {"score": self.game.score}
        if self.render_mode == "human":
            self.render()
        return obs, info

    def step(self, action: int):
        result = self.game.step(int(action))
        obs = self._get_obs()
        terminated = result.terminated
        truncated = False  # episodes only end via game-over, not a time limit here
        info = {"score": self.game.score, "ate_food": result.ate_food, **result.info}

        if self.render_mode == "human":
            self.render()

        return obs, result.reward, terminated, truncated, info

    def render(self):
        if self.render_mode != "human":
            return
        if self._renderer is None:
            from snake_env.renderer import SnakeRenderer
            self._renderer = SnakeRenderer(self.game, fps=self.metadata["render_fps"])
        self._renderer.draw()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
