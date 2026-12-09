"""Recorded human games as intent-training rows."""

import json
from pathlib import Path

import numpy as np
from cogrid.envs import registry
from ha2.world import DIRECTIONS, INGREDIENTS, World

from intent_predictor import HORIZON, TASKS

CARDINAL = {0, 1, 2, 3}


def collect(directory):
    files = sorted(Path(directory).glob("gameplay-*.json"))
    if not files:
        raise FileNotFoundError(f"No gameplay-*.json files in {directory}")
    worlds, people = {}, []
    for path in files:
        for episode in json.loads(path.read_text(encoding="utf-8"))["episodes"]:
            key = (episode["layout"], episode["menu"])
            if key not in worlds:
                worlds[key] = _world(*key)
            people.extend(_episode(worlds[key], episode))
    return people


def _world(layout, menu):
    world = World(layout, menu, feature_version=3)
    world.env = registry.make(f"OvercookedV2-{layout}-{menu}")
    world.reset(seed=0)
    world.pots = world.extra("open_pot_positions").copy()
    return world


def _task(world, held, after, face, terrain):
    if held == after:
        return None
    names = {world.ids[name]: name for name in INGREDIENTS}
    plate, counter = world.ids["plate"], world.ids["counter"]
    recipes = {int(item) for item in world.recipe_ids}
    pots = [tuple(int(value) for value in pot) for pot in np.asarray(world.pots)]
    pot = pots.index(face) if face in pots else None
    if held == -1 and after in names:
        name = names[after]
        if terrain in (world.ids[name], world.ids[f"{name}_stack"]):
            return f"get_{name}"
        if terrain == counter:
            return "get_from_counter"
    if held == -1 and after == plate:
        if terrain in (plate, world.ids["plate_stack"]):
            return "get_plate"
        if terrain == counter:
            return "get_from_counter"
    if held == -1 and after in recipes and terrain == counter:
        return "get_from_counter"
    if held in names and after == -1 and pot is not None:
        return f"fill_pot_{pot}"
    if held == plate and after in recipes and pot is not None:
        return f"get_soup_pot_{pot}"
    if held in recipes and after == -1 and terrain == world.ids["open_delivery_zone"]:
        return "deliver"
    if held != -1 and after == -1 and terrain == counter:
        return "put_on_counter"
    return None


def _facing(world, agent):
    position = np.asarray(world.state.agent_pos[agent])
    face = tuple(int(value) for value in position + DIRECTIONS[int(world.state.agent_dir[agent])])
    height, width = world.state.object_type_map.shape
    inside = 0 <= face[0] < height and 0 <= face[1] < width
    return face, int(world.state.object_type_map[face]) if inside else -1


def _moves(actions, start):
    chosen = [int(action) for action in actions[start:] if int(action) in CARDINAL][:HORIZON]
    return chosen + [-1] * (HORIZON - len(chosen))


def _episode(world, episode):
    world.reset(seed=int(episode["seed"]))
    frames = [[], []]
    for index, pair in enumerate(zip(episode["p1"], episode["p2"])):
        for agent in range(2):
            if not np.array_equal(world.state.agent_pos[agent], pair[agent]["position"]):
                raise RuntimeError(
                    f"Seed {episode['seed']} diverges at step {index} for chef {agent}"
                )
            face, terrain = _facing(world, agent)
            frames[agent].append(
                {
                    "obs": world.manager_obs(agent).copy(),
                    "action": int(pair[agent]["action"]),
                    "held": int(world.state.agent_inv[agent, 0]),
                    "face": face,
                    "terrain": terrain,
                }
            )
        world.step([pair[0]["action"], pair[1]["action"]])
        for agent in range(2):
            frames[agent][-1]["after"] = int(world.state.agent_inv[agent, 0])
    people, wait = [], TASKS.index("wait")
    for agent, trace in enumerate(frames):
        actions = [frame["action"] for frame in trace]
        events = []
        for index, frame in enumerate(trace):
            if frame["action"] != 4:
                continue
            name = _task(world, frame["held"], frame["after"], frame["face"], frame["terrain"])
            if name is not None:
                events.append((index, TASKS.index(name)))
        tasks = np.full(len(trace), wait, dtype=np.int64)
        cursor = 0
        for index in range(len(trace)):
            while cursor < len(events) and events[cursor][0] < index:
                cursor += 1
            if cursor < len(events):
                tasks[index] = events[cursor][1]
        people.append(
            {
                "seed": int(episode["seed"]),
                "agent": agent,
                "obs": np.stack([frame["obs"] for frame in trace]).astype(np.float32),
                "task": tasks,
                "motion": np.asarray(
                    [_moves(actions, index) for index in range(len(trace))], dtype=np.int64
                ),
                "events": np.asarray([task for _, task in events], dtype=np.int64),
            }
        )
    return people
