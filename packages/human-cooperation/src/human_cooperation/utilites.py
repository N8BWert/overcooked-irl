"""
Utilities in playing a cooperative game in the overcooked environment.
"""

import pygame
from cogrid.cogrid_env import CoGridEnv
from cogrid.envs.overcooked import v2_objects
from common.ui_utilities import draw_orders

from human_cooperation import ORDER_DISPLAY_HEIGHT, SCALE, TICK_MS


def read_action(keys: list[int], pending: set[int], scheme: dict[str, dict[int, int]], noop: int) -> int:
    for k, a in scheme["act"].items():
        if k in pending:
            return a
    for k, a in scheme["move"].items():
        if k in pending:
            return a
    for k, a in scheme["move"].items():
        if keys[k]:
            return a
    return noop

def draw_frame(screen: pygame.Surface, env: CoGridEnv, score):
    results = [r.result for r in v2_objects.OPEN_POT_RECIPES]
    frame = env.get_full_render()
    h, w = frame.shape[:2]
    surf = pygame.surfarray.make_surface(frame.swapaxes(0, 1))
    surf = pygame.transform.scale(surf, (w * SCALE, h * SCALE))
    screen.fill((20, 20, 20))
    screen.blit(surf, (0, ORDER_DISPLAY_HEIGHT))
    draw_orders(screen, env, results)
    text = pygame.font.Font(None, 28).render(str(int(score)), True, (255, 255, 255))
    screen.blit(text, (screen.get_width() - text.get_width() - 8, 8))

def show_seconds(original_render):
    def pot_timer_to_seconds(self, tile_img):
        steps = self.cooking_timer
        if steps == 0:
            self.cooking_timer = "F"
        else:
            self.cooking_timer = f"{steps * TICK_MS / 1000:.0f}s"
        original_render(self, tile_img)
        self.cooking_timer = steps
    return pot_timer_to_seconds
