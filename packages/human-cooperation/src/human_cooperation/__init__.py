"""
Useful constants for the human-cooperation package.
"""


import pygame

# Player 1 action scheme
P1_ACTION_SCHEME = {
    "move": {
        pygame.K_w: 0,
        pygame.K_s: 1,
        pygame.K_a: 2,
        pygame.K_d: 3,
    },
    "act": {
        pygame.K_e: 4,
        pygame.K_q: 5
    }
}
# Player 2 action scheme
P2_ACTION_SCHEME = {
    "move": {
        pygame.K_i: 0,
        pygame.K_k: 1,
        pygame.K_j: 2,
        pygame.K_l: 3,
    },
    "act": {
        pygame.K_o: 4,
        pygame.K_u: 5
    }
}
# The number of milliseconds between each game tick
TICK_MS: int = 200
# The height of the order display area in pixels
ORDER_DISPLAY_HEIGHT: int = 64
# The scale factor for the game window size
SCALE: int = 2
