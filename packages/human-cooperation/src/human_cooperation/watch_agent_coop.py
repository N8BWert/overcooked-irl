"""
Watch two agents from the same fcp checkpoint play together in a human-cooperation environment.
"""

import argparse
import os
import random
from dataclasses import replace

import pygame
from cogrid.envs import registry
from cogrid.envs.overcooked import v2_objects
from common import ORDER_TIME_LIMIT
from common.curriculum.no_deadline import register_no_deadline_layout
from common.layout import register_layout
from fcp.agent import FCPAgent

from human_cooperation import ORDER_DISPLAY_HEIGHT, SCALE, TICK_MS
from human_cooperation.save_gameplay import GameplayLog
from human_cooperation.utilites import draw_frame, show_seconds


def parse_args() -> tuple[str, str, int]:
    """
    Parse command line arguments 
    """
    parser = argparse.ArgumentParser(description="Play Overcooked with a checkpointed FCP agent")
    parser.add_argument("--layout", type=str, help="The layout to use for the game.", default="kitchen")
    parser.add_argument("--menu", type=str, help="The menu to use for the game.", default="menu1")
    parser.add_argument("--agent", type=int, help="The index of the agent to use.", default=0)
    args = parser.parse_args()
    return args.layout, args.menu, int(args.agent)

def build_agent(agent_index: int, time_limit: int) -> FCPAgent:
    """
    Build an FCP agent from a checkpoint.

    Args:
        agent_index: The index of the agent to use.
    Returns:
        An FCPAgent instance.
    """
    return FCPAgent(
        checkpoint_path=f"{os.path.dirname(__file__)}/../../../../fcp-self-play/{agent_index}/ckpt_1980.msgpack",
        time_limit=time_limit,
    )

def main():
    layout_name, menu_name, agent = parse_args()
    # registry_name = register_layout(layout_name, menu_name)
    registry_name = register_no_deadline_layout(layout_name, menu_name)
    env = registry.make(registry_name, render_mode="rgb_array")
    agent_1 = build_agent(agent, 999999999)
    agent_2 = build_agent(agent, 999999999)
    seed = 1
    obs, info = env.reset(seed=seed)
    p1, p2 = env.possible_agents[:2]
    v2_objects.OPEN_POT_RECIPES[:] = [replace(recipe, cook_time=25) for recipe in v2_objects.OPEN_POT_RECIPES]
    v2_objects.OpenPot.render = show_seconds(v2_objects.OpenPot.render)

    pygame.init()
    h, w = env.get_full_render().shape[:2]
    screen = pygame.display.set_mode((w * SCALE, h * SCALE + ORDER_DISPLAY_HEIGHT))
    clock = pygame.time.Clock()
    last_tick, pending = 0, set()
    no_record = False
    cont = True
    gameplay_log = GameplayLog(layout_name, menu_name, no_record)
    gameplay_log.start_episode(seed)
    score = 0

    running = True
    try:
        while running:
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    running = False
                elif e.type == pygame.KEYDOWN:
                    pending.add(e.key)

            now = pygame.time.get_ticks()
            if now - last_tick >= TICK_MS:
                # Get the agent's action from the FCP agent
                p1_action = agent_1.act(
                    observation=obs[p1],
                    order_recipe=env._env_state.extra_state["overcooked.order_recipe"],
                    order_timer=env._env_state.extra_state["overcooked.order_timer"],
                    deterministic=False
                )
                p2_action = agent_2.act(
                    observation=obs[p2],
                    order_recipe=env._env_state.extra_state["overcooked.order_recipe"],
                    order_timer=env._env_state.extra_state["overcooked.order_timer"],
                    deterministic=False
                )
                actions = {
                    p1: p1_action,
                    p2: p2_action
                }
                pending.clear()
                gameplay_log.record(env, actions)   
                obs, rewards, terms, truncs, info = env.step(actions)
                agent_1.prev_reward = float(rewards[p1])
                agent_2.prev_reward = float(rewards[p2])
                score += sum(rewards.values())
                last_tick = now
                if not env.agents:
                    if cont:
                        gameplay_log.finish_episode()
                        score = 0
                        seed = random.randrange(0, 1000000)
                        obs, info = env.reset(seed=seed)
                        agent_1.reset()
                        agent_2.reset()
                        gameplay_log.start_episode(seed)
                    else:
                        running = False

                # Render the environment
                draw_frame(screen, env, score)

            pygame.display.flip()
            clock.tick(60)
    finally:
        if gameplay_log._episode:
            gameplay_log.finish_episode()
            gameplay_log.save()
    pygame.quit()
