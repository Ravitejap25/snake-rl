"""
Play Snake yourself with arrow keys — useful for sanity-checking the
game rules feel right before training an agent on them.

Run with:
    python scripts/play_human.py
"""

import pygame
from snake_env.snake_game import SnakeGame, Direction
from snake_env.renderer import SnakeRenderer

KEY_TO_DIRECTION = {
    pygame.K_UP: Direction.UP,
    pygame.K_RIGHT: Direction.RIGHT,
    pygame.K_DOWN: Direction.DOWN,
    pygame.K_LEFT: Direction.LEFT,
}


def main():
    game = SnakeGame(grid_size=12)
    renderer = SnakeRenderer(game, fps=10)

    running = True
    while running:
        action = game.direction  # keep moving in the current direction by default
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN and event.key in KEY_TO_DIRECTION:
                action = KEY_TO_DIRECTION[event.key]

        if not game.game_over:
            game.step(int(action))
        renderer.draw()

        if game.game_over:
            print(f"Game over! Final score: {game.score}")
            running = False

    renderer.close()


if __name__ == "__main__":
    main()
