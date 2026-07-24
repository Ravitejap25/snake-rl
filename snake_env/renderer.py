"""
Pygame rendering for SnakeGame. Deliberately separate from snake_game.py
so the game rules can be unit tested without pygame/a display (see
tests/test_snake_game.py), matching the same "human_review" separation
of concerns principle used elsewhere in this portfolio: keep decision
logic independent of its I/O layer.
"""

import pygame
from snake_env.snake_game import SnakeGame

CELL_SIZE = 30
BG_COLOR = (20, 20, 20)
GRID_COLOR = (40, 40, 40)
SNAKE_BODY_COLOR = (0, 180, 0)
SNAKE_HEAD_COLOR = (0, 255, 0)
FOOD_COLOR = (220, 50, 50)
TEXT_COLOR = (230, 230, 230)


class SnakeRenderer:
    def __init__(self, game: SnakeGame, fps: int = 12):
        pygame.init()
        self.game = game
        self.fps = fps
        size = game.grid_size * CELL_SIZE
        self.screen = pygame.display.set_mode((size, size + 40))
        pygame.display.set_caption("Snake RL")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("consolas", 22)

    def draw(self) -> None:
        self.screen.fill(BG_COLOR)

        for x in range(self.game.grid_size):
            for y in range(self.game.grid_size):
                rect = pygame.Rect(x * CELL_SIZE, y * CELL_SIZE, CELL_SIZE, CELL_SIZE)
                pygame.draw.rect(self.screen, GRID_COLOR, rect, 1)

        for segment in self.game.snake[1:]:
            self._draw_cell(segment, SNAKE_BODY_COLOR)
        self._draw_cell(self.game.snake[0], SNAKE_HEAD_COLOR)
        self._draw_cell(self.game.food, FOOD_COLOR)

        score_surface = self.font.render(f"Score: {self.game.score}", True, TEXT_COLOR)
        self.screen.blit(score_surface, (8, self.game.grid_size * CELL_SIZE + 8))

        pygame.display.flip()
        self.clock.tick(self.fps)

    def _draw_cell(self, pos: tuple[int, int], color: tuple[int, int, int]) -> None:
        x, y = pos
        rect = pygame.Rect(x * CELL_SIZE + 1, y * CELL_SIZE + 1, CELL_SIZE - 2, CELL_SIZE - 2)
        pygame.draw.rect(self.screen, color, rect)

    def close(self) -> None:
        pygame.quit()
