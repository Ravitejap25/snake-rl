try:
    from gymnasium.envs.registration import register

    register(
        id="Snake-v0",
        entry_point="snake_env.gym_env:SnakeEnv",
        max_episode_steps=None,  # SnakeGame handles its own starvation timeout
    )
except ImportError:
    # gymnasium isn't installed. This is fine for anyone who only needs
    # snake_env.snake_game (the pure game logic, e.g. for unit tests) —
    # it just means Snake-v0 won't be registered with gym.make().
    pass
