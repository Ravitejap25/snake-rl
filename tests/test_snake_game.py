import numpy as np
from snake_env.snake_game import SnakeGame, Direction


def test_reset_initial_state():
    game = SnakeGame(grid_size=12, seed=42)
    assert len(game.snake) == 3
    assert game.score == 0
    assert not game.game_over


def test_basic_move_advances_head():
    game = SnakeGame(grid_size=12, seed=1)
    initial_head = game.snake[0]
    result = game.step(Direction.RIGHT)
    assert not result.terminated
    assert game.snake[0] != initial_head


def test_180_reversal_is_ignored_not_fatal():
    game = SnakeGame(grid_size=12, seed=1)
    game.direction = Direction.RIGHT
    result = game.step(Direction.LEFT)
    assert not result.terminated
    assert game.direction == Direction.RIGHT


def test_wall_collision_terminates_with_penalty():
    game = SnakeGame(grid_size=5, seed=1)
    game.snake = [(4, 2), (3, 2), (2, 2)]
    game.direction = Direction.RIGHT
    result = game.step(Direction.RIGHT)
    assert result.terminated
    assert result.reward == -10.0


def test_self_collision_into_body_segment_terminates():
    game = SnakeGame(grid_size=12, seed=1)
    # (4,5) is a middle body segment here, not the tail
    game.snake = [(5, 5), (6, 5), (6, 6), (5, 6), (4, 6), (4, 5), (3, 5)]
    game.direction = Direction.UP
    result = game.step(Direction.LEFT)
    assert result.terminated


def test_moving_into_vacating_tail_cell_is_legal():
    game = SnakeGame(grid_size=12, seed=1)
    game.snake = [(5, 5), (6, 5), (6, 6), (5, 6), (4, 6), (4, 5)]  # (4,5) IS the tail
    game.direction = Direction.UP
    result = game.step(Direction.LEFT)
    assert not result.terminated


def test_eating_food_increases_score_and_length():
    game = SnakeGame(grid_size=12, seed=1)
    game.snake = [(5, 5), (4, 5), (3, 5)]
    game.direction = Direction.RIGHT
    game.food = (6, 5)
    old_len = len(game.snake)
    result = game.step(Direction.RIGHT)
    assert result.ate_food
    assert game.score == 1
    assert len(game.snake) == old_len + 1
    assert result.reward == 10.0


def test_grid_observation_shape_and_dtype():
    game = SnakeGame(grid_size=12, seed=1)
    obs = game.get_grid_observation()
    assert obs.shape == (12, 12, 3)
    assert obs.dtype == np.uint8


def test_vector_observation_shape():
    game = SnakeGame(grid_size=12, seed=1)
    obs = game.get_vector_observation()
    assert obs.shape == (11,)


def test_food_never_spawns_on_snake_body():
    game = SnakeGame(grid_size=6, seed=3)
    for _ in range(50):
        assert game.food not in game.snake
        # force-feed food repeatedly to cycle spawn locations
        head = game.snake[0]
        game.food = head  # ensure next move eats
        dx = 1 if head[0] < game.grid_size - 1 else -1
        game.snake[0] = (head[0] + dx, head[1])
        game.food = game._spawn_food()


def test_step_after_game_over_raises():
    game = SnakeGame(grid_size=5, seed=1)
    game.snake = [(4, 2), (3, 2), (2, 2)]
    game.direction = Direction.RIGHT
    game.step(Direction.RIGHT)  # triggers wall collision
    assert game.game_over
    try:
        game.step(Direction.RIGHT)
        assert False, "expected RuntimeError after game_over"
    except RuntimeError:
        pass
