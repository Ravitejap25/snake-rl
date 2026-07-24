"""
Core Snake game logic, deliberately kept free of any rendering
dependency (pygame). This separation means the rules of the game —
movement, collision, food spawning, scoring — can be unit tested in any
environment, including headless CI, without needing a display or even
pygame installed. Rendering lives in renderer.py; the Gym wrapper lives
in gym_env.py.
"""

from dataclasses import dataclass, field
from enum import IntEnum
import numpy as np


class Direction(IntEnum):
    UP = 0
    RIGHT = 1
    DOWN = 2
    LEFT = 3


_DIRECTION_VECTORS = {
    Direction.UP: (0, -1),
    Direction.RIGHT: (1, 0),
    Direction.DOWN: (0, 1),
    Direction.LEFT: (-1, 0),
}

_OPPOSITE = {
    Direction.UP: Direction.DOWN,
    Direction.DOWN: Direction.UP,
    Direction.LEFT: Direction.RIGHT,
    Direction.RIGHT: Direction.LEFT,
}


@dataclass
class StepResult:
    reward: float
    terminated: bool
    ate_food: bool
    info: dict = field(default_factory=dict)


class SnakeGame:
    """
    Grid-based Snake on a `grid_size` x `grid_size` board. Coordinates are
    (x, y) with (0, 0) at the top-left, matching typical pygame/image
    conventions so the CNN observation mode in gym_env.py needs no
    additional transposition.
    """

    def __init__(self, grid_size: int = 12, seed: int | None = None):
        self.grid_size = grid_size
        self._rng = np.random.default_rng(seed)
        self.reset()

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        center = self.grid_size // 2
        # Start with a length-3 snake, head first.
        self.snake = [(center, center), (center - 1, center), (center - 2, center)]
        self.direction = Direction.RIGHT
        self.score = 0
        self.steps_since_food = 0
        self.game_over = False
        self._max_steps_without_food = self.grid_size * self.grid_size * 2
        self.food = self._spawn_food()

    def _spawn_food(self) -> tuple[int, int]:
        occupied = set(self.snake)
        free_cells = [
            (x, y)
            for x in range(self.grid_size)
            for y in range(self.grid_size)
            if (x, y) not in occupied
        ]
        if not free_cells:
            # Board is full — snake fills the entire grid, a win condition.
            return self.snake[0]
        idx = int(self._rng.integers(0, len(free_cells)))
        return free_cells[idx]

    def _is_opposite(self, new_direction: Direction) -> bool:
        return new_direction == _OPPOSITE[self.direction]

    def step(self, action: int) -> StepResult:
        """
        Applies an action (a Direction value 0-3). A 180-degree reversal
        is ignored (the snake keeps its current direction) rather than
        ending the episode — this matches standard Snake rules, where
        you physically cannot reverse into your own neck.
        """
        if self.game_over:
            raise RuntimeError("step() called after game_over; call reset() first.")

        new_direction = Direction(action)
        if not self._is_opposite(new_direction):
            self.direction = new_direction

        dx, dy = _DIRECTION_VECTORS[self.direction]
        head_x, head_y = self.snake[0]
        new_head = (head_x + dx, head_y + dy)

        # Distance-based shaping: small reward for moving closer to food,
        # small penalty for moving away. This is what makes early training
        # tractable — without it, food (a sparse reward) is hard to find
        # by random exploration alone on anything but a tiny grid.
        old_dist = abs(head_x - self.food[0]) + abs(head_y - self.food[1])
        new_dist = abs(new_head[0] - self.food[0]) + abs(new_head[1] - self.food[1])
        shaping_reward = 1.0 if new_dist < old_dist else -1.0

        # --- Collision checks ---
        out_of_bounds = not (0 <= new_head[0] < self.grid_size and 0 <= new_head[1] < self.grid_size)
        # The tail cell will vacate this step (unless we just ate), so it's
        # not a collision to move into where the tail currently is.
        will_eat = new_head == self.food
        body_to_check = self.snake if will_eat else self.snake[:-1]
        hits_self = new_head in body_to_check

        if out_of_bounds or hits_self:
            self.game_over = True
            return StepResult(reward=-10.0, terminated=True, ate_food=False, info={"cause": "collision"})

        self.snake.insert(0, new_head)

        if will_eat:
            self.score += 1
            self.steps_since_food = 0
            self.food = self._spawn_food()
            reward = 10.0
            ate_food = True
        else:
            self.snake.pop()
            self.steps_since_food += 1
            reward = shaping_reward
            ate_food = False

        # Prevent an agent from looping forever without making progress.
        if self.steps_since_food >= self._max_steps_without_food:
            self.game_over = True
            return StepResult(reward=-10.0, terminated=True, ate_food=False, info={"cause": "starvation"})

        return StepResult(reward=reward, terminated=False, ate_food=ate_food, info={})

    def get_grid_observation(self) -> np.ndarray:
        """
        Returns a (grid_size, grid_size, 3) uint8 array: channel 0 = snake
        body, channel 1 = snake head, channel 2 = food. Suitable for a
        CNN policy.
        """
        grid = np.zeros((self.grid_size, self.grid_size, 3), dtype=np.uint8)
        for (x, y) in self.snake[1:]:
            grid[y, x, 0] = 255
        head_x, head_y = self.snake[0]
        grid[head_y, head_x, 1] = 255
        food_x, food_y = self.food
        grid[food_y, food_x, 2] = 255
        return grid

    def get_vector_observation(self) -> np.ndarray:
        """
        Returns a small feature vector for an MLP policy: danger
        straight/right/left of the head, current direction (one-hot),
        and food direction relative to the head. 11 features total,
        matching the standard compact representation used in most
        Snake-RL implementations.
        """
        head_x, head_y = self.snake[0]

        def _would_collide(direction: Direction) -> bool:
            dx, dy = _DIRECTION_VECTORS[direction]
            nx, ny = head_x + dx, head_y + dy
            if not (0 <= nx < self.grid_size and 0 <= ny < self.grid_size):
                return True
            return (nx, ny) in self.snake[:-1]

        left_dir = Direction((self.direction - 1) % 4)
        right_dir = Direction((self.direction + 1) % 4)

        danger_straight = _would_collide(self.direction)
        danger_right = _would_collide(right_dir)
        danger_left = _would_collide(left_dir)

        direction_one_hot = [self.direction == d for d in Direction]

        food_x, food_y = self.food
        food_left = food_x < head_x
        food_right = food_x > head_x
        food_up = food_y < head_y
        food_down = food_y > head_y

        return np.array(
            [
                danger_straight, danger_right, danger_left,
                *direction_one_hot,
                food_left, food_right, food_up, food_down,
            ],
            dtype=np.float32,
        )
