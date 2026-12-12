"""
Play overcooked with a single human player to collect some data for
boostrapping a reinforcement learning agent for the FCP pool.
"""

import argparse
import random
from dataclasses import replace

import pygame
from cogrid.envs import registry
from cogrid.envs.overcooked import v2_objects
from common.curriculum.no_deadline import register_no_deadline_layout
from common.layout import register_layout
from human_cooperation import (
    ORDER_DISPLAY_HEIGHT,
    P1_ACTION_SCHEME,
    P2_ACTION_SCHEME,
    SCALE,
    TICK_MS,
)
from human_cooperation.save_gameplay import GameplayLog
from human_cooperation.utilites import draw_frame, read_action, show_seconds


def parse_args() -> str:
    """
    Parse command line arguments to get the layout name.

    Returns:
        A tuple containing the layout name and menu name.
    """
    parser = argparse.ArgumentParser(description="Play Overcooked with two human players.")
    parser.add_argument("-o", "--out-dir", type=str, help="The output directory to save the collected data to", default="out")
    args = parser.parse_args()
    return args.out_dir

def main():
    out_dir = parse_args()
    registry_name = register_no_deadline_layout("kitchen", "menu1")
    cont = False
    env = registry.make(registry_name, render_mode="rgb_array")
    seed = random.randrange(0, 1000000)
    obs, info = env.reset(seed=seed)
    p1, p2 = env.possible_agents[:2]
    v2_objects.OPEN_POT_RECIPES[:] = [replace(recipe, cook_time=25) for recipe in v2_objects.OPEN_POT_RECIPES]
    v2_objects.OpenPot.render = show_seconds(v2_objects.OpenPot.render)

    pygame.init()
    h, w = env.get_full_render().shape[:2]
    screen = pygame.display.set_mode((w * SCALE, h * SCALE + ORDER_DISPLAY_HEIGHT))
    clock = pygame.time.Clock()
    last_tick, pending = 0, set()
    score = 0

    # We are going to collect the agent's observation, encoded active orders, previous action
    # previous reward, episode/sequence reset, and action
    observations = []
    orders = []
    previous_actions = []
    previous_rewards = []
    resets = []
    actions = []

    running = True
    ticks = 0
    while running:
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                running = False
            elif e.type == pygame.KEYDOWN:
                pending.add(e.key)

        now = pygame.time.get_ticks()
        if now - last_tick >= TICK_MS:
            ticks += 1
            keys = pygame.key.get_pressed()
            actions = {
                p1: read_action(keys, pending, P1_ACTION_SCHEME, noop=6),
                p2: read_action(keys, pending, P2_ACTION_SCHEME, noop=6),
            }
            pending.clear()
            obs, rewards, terms, truncs, info = env.step(actions)
            score += sum(rewards.values())
            last_tick = now

            if not env.agents:
                running = False

            # Render the environment
            draw_frame(screen, env, score)

        pygame.display.flip()
        clock.tick(60)
    pygame.quit()