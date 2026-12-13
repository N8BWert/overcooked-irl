"""
Play Overcooked with two human players.
"""

import argparse
import random
from dataclasses import replace

import pygame
from cogrid.envs import registry
from cogrid.envs.overcooked import v2_objects
from common import ORDER_TIME_LIMIT
from common.curriculum.no_deadline import register_no_deadline_layout_with_menu
from common.layout import register_layout
from common.utilities import make_encode_orders_fn

from human_cooperation import (
    ORDER_DISPLAY_HEIGHT,
    P1_ACTION_SCHEME,
    P2_ACTION_SCHEME,
    SCALE,
    TICK_MS,
)
from human_cooperation.save_gameplay import GameplayLog
from human_cooperation.utilites import draw_frame, read_action, show_seconds


def parse_args() -> tuple[str, str, bool, bool]:
    """
    Parse command line arguments to get the layout name.

    Returns:
        A tuple containing the layout name and menu name.
    """
    parser = argparse.ArgumentParser(description="Play Overcooked with two human players.")
    parser.add_argument("--layout", type=str, help="The layout to use for the game.", default="kitchen")
    parser.add_argument("--menu", type=str, help="The menu to use for the game.", default="menu1")
    parser.add_argument("--no-record", action="store_true", help="Set to not record the gameplay.")
    parser.add_argument("--cont", action="store_true", help="Continuous gameplay.")
    args = parser.parse_args()
    return args.layout, args.menu, args.no_record, args.cont

def main():
    recipes = [
        "soup_mushroom_onion_tomato",
        "onion_soup",
        "tomato_soup",
        "soup_mushroom_mushroom_mushroom",
        "soup_broccoli_broccoli_broccoli",
        "soup_broccoli_broccoli_onion",
        "soup_broccoli_broccoli_tomato",
        "soup_broccoli_broccoli_mushroom",
        "soup_broccoli_mushroom_mushroom",
        "soup_broccoli_mushroom_onion",
        "soup_broccoli_mushroom_tomato",
        "soup_broccoli_onion_onion",
        "soup_broccoli_onion_tomato",
        "soup_broccoli_tomato_tomato",
        "soup_mushroom_mushroom_onion",
        "soup_mushroom_mushroom_tomato",
        "soup_mushroom_onion_onion",
        "soup_mushroom_tomato_tomato",
        "soup_onion_onion_tomato",
        "soup_onion_tomato_tomato"
    ]
    registry_name = register_no_deadline_layout_with_menu(
        "simple_kitchen",
        "menu1",
        {recipes[i] : 1.0 / len(recipes) for i in range(len(recipes))}
    )
    # layout_name, menu_name, no_record, cont = parse_args()
    # registry_name = register_layout(layout_name, menu_name)
    env = registry.make(registry_name, render_mode="rgb_array")
    seed = random.randrange(0, ORDER_TIME_LIMIT)
    obs, info = env.reset(seed=seed)
    p1, p2 = env.possible_agents[:2]
    v2_objects.OPEN_POT_RECIPES[:] = [replace(recipe, cook_time=25) for recipe in v2_objects.OPEN_POT_RECIPES]
    v2_objects.OpenPot.render = show_seconds(v2_objects.OpenPot.render)

    order_encoder = make_encode_orders_fn(time_limit=100000)

    pygame.init()
    h, w = env.get_full_render().shape[:2]
    screen = pygame.display.set_mode((w * SCALE, h * SCALE + ORDER_DISPLAY_HEIGHT))
    clock = pygame.time.Clock()
    last_tick, pending = 0, set()
    # gameplay_log = GameplayLog(layout_name, menu_name, no_record)
    # gameplay_log.start_episode(seed)
    score = 0

    running = True
    ticks = 0
    try:
        while running:
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    running = False
                elif e.type == pygame.KEYDOWN:
                    pending.add(e.key)

            now = pygame.time.get_ticks()
            if now - last_tick >= TICK_MS:
                print(f"Tick: {ticks}")
                # print(f"Orders: {order_encoder(env._env_state.extra_state["overcooked.order_recipe"], env._env_state.extra_state["overcooked.order_timer"])}")
                ticks += 1
                keys = pygame.key.get_pressed()
                actions = {
                    p1: read_action(keys, pending, P1_ACTION_SCHEME, noop=6),
                    p2: read_action(keys, pending, P2_ACTION_SCHEME, noop=6)
                }
                pending.clear()
                # gameplay_log.record(env, actions)   
                obs, rewards, terms, truncs, info = env.step(actions)
                score += sum(rewards.values())
                last_tick = now
                if not env.agents:
                    # if cont:
                    #     gameplay_log.finish_episode()
                    #     score = 0
                    #     seed = random.randrange(0, 1000000)
                    #     obs, info = env.reset(seed=seed)
                    #     gameplay_log.start_episode(seed)
                    # else:
                    running = False

                # Render the environment
                draw_frame(screen, env, score)

            pygame.display.flip()
            clock.tick(60)
    finally:
        # if gameplay_log._episode:
        #     gameplay_log.finish_episode()
        #     gameplay_log.save()
        pass
    pygame.quit()