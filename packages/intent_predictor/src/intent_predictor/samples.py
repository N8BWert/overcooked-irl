"""Replay recorded human games and construct weakly supervised targets.

Task labels describe the next recognized successful interaction, not verified
mental intentions. Unresolved episode tails have target -1 and are not scored.
Pickup labels prioritize the item even on counters. Manager task targets retain
legacy meanings and are used only to construct the input observation.
Motion targets cover the next five environment steps, with non-moves masked.
"""

import hashlib
import json
from copy import deepcopy
from functools import partial
from pathlib import Path

import numpy as np
from cogrid.envs import _make_v2_env, registry
from cogrid.envs.overcooked.config import build_order_extra_state, build_order_hud_fn
from common.layout import build_order_tick
from ha2.world import DIRECTIONS, INGREDIENTS, World

from intent_predictor import HORIZON, OBSERVATION, TASKS
from intent_predictor.artifacts import text_sha256

CARDINAL = {0, 1, 2, 3}
# Fixed replay setting for the bundled human dataset.
REPLAY_ORDER_TIME_LIMIT = 225
LABEL_VERSION = "next-successful-interaction-v4-item-priority"
MOTION_VERSION = f"environment-offsets-0-to-{HORIZON - 1}-direction-conditional"


def validate_episode(episode):
    """Reject malformed traces instead of silently truncating with zip()."""
    for key in ("seed", "layout", "menu", "p1", "p2"):
        if key not in episode:
            raise ValueError(f"Episode is missing {key}")
    if not episode["p1"] or len(episode["p1"]) != len(episode["p2"]):
        raise ValueError("Player traces must be nonempty and have equal lengths")
    for player in ("p1", "p2"):
        for index, frame in enumerate(episode[player]):
            position = frame.get("position", [])
            if len(position) != 2 or any(type(x) is not int for x in position):
                raise ValueError(f"Invalid position at {player} step {index}")
            action = frame.get("action")
            if type(action) is not int or action not in range(7):
                raise ValueError(f"Invalid action at {player} step {index}")


def collect(directory):
    files = sorted(Path(directory).glob("gameplay-*.json"))
    if not files:
        raise FileNotFoundError(f"No gameplay-*.json files in {directory}")
    worlds, people, seen = {}, [], set()
    try:
        for path in files:
            raw = path.read_bytes()
            source_hash = text_sha256(raw)
            episodes = json.loads(raw)["episodes"]
            if not episodes:
                raise ValueError(f"No episodes in {path}")
            for index, episode in enumerate(episodes):
                validate_episode(episode)
                digest = hashlib.sha256(
                    json.dumps(episode, sort_keys=True, separators=(",", ":")).encode()
                ).hexdigest()
                if digest in seen:
                    raise ValueError(f"Duplicate episode in {path}, episode {index}")
                seen.add(digest)
                key = (episode["layout"], episode["menu"])
                if key not in worlds:
                    worlds[key] = _world(*key)
                traces = _episode(worlds[key], episode)
                for trace in traces:
                    trace.update(
                        source_file=path.name,
                        source_sha256=source_hash,
                        episode_id=f"{path.name}:{index}",
                        episode_sha256=digest,
                        layout=episode["layout"],
                        menu=episode["menu"],
                    )
                people.extend(traces)
                print(
                    f"Replayed {path.name}:{index}: {len(episode['p1'])} joint steps",
                    flush=True,
                )
    finally:
        for world in worlds.values():
            world.env.close()
    return people


def _world(layout, menu):
    world = World(layout, menu, feature_version=3)
    world.env.close()
    name = f"OvercookedV2-{layout}-{menu}"
    config = deepcopy(registry.ENVIRONMENT_REGISTRY[name].keywords["config"])
    config["orders"]["time_limit"] = REPLAY_ORDER_TIME_LIMIT
    config["tick_fn"] = build_order_tick(
        config["orders"], [recipe.result for recipe in world.recipes]
    )
    config["extra_state_init_fn"] = partial(build_order_extra_state, config["orders"])
    config["render_hud_fn"] = build_order_hud_fn(config["orders"])
    for reward in config["rewards"]:
        if hasattr(reward, "order_time_limit"):
            reward.order_time_limit = REPLAY_ORDER_TIME_LIMIT
    world.env = _make_v2_env(config)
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
        if terrain in (world.ids[name], world.ids[f"{name}_stack"], counter):
            return f"get_{name}"
    if (
        held == -1
        and after == plate
        and terrain in (plate, world.ids["plate_stack"], counter)
    ):
        return "get_plate"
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
    face = tuple(
        int(value) for value in position + DIRECTIONS[int(world.state.agent_dir[agent])]
    )
    height, width = world.state.object_type_map.shape
    inside = 0 <= face[0] < height and 0 <= face[1] < width
    return face, int(world.state.object_type_map[face]) if inside else -1


def _moves(actions, start):
    chosen = [
        int(a) if int(a) in CARDINAL else -1 for a in actions[start : start + HORIZON]
    ]
    return chosen + [-1] * (HORIZON - len(chosen))


def _task_labels(length, events):
    tasks = np.full(length, -1, dtype=np.int64)
    deadlines = np.full(length, -1, dtype=np.int64)
    start = 0
    for index, task in events:
        tasks[start : index + 1] = task
        deadlines[start : index + 1] = index
        start = index + 1
    return tasks, deadlines


def _episode(world, episode):
    validate_episode(episode)
    world.reset(seed=int(episode["seed"]))
    frames = [[], []]
    for index, pair in enumerate(zip(episode["p1"], episode["p2"])):
        for agent in range(2):
            if not np.array_equal(
                world.state.agent_pos[agent], pair[agent]["position"]
            ):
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
    people = []
    for agent, trace in enumerate(frames):
        actions = [frame["action"] for frame in trace]
        events = []
        for index, frame in enumerate(trace):
            if frame["action"] != 4:
                continue
            name = _task(
                world, frame["held"], frame["after"], frame["face"], frame["terrain"]
            )
            if name is not None:
                events.append((index, TASKS.index(name)))
        tasks, deadlines = _task_labels(len(trace), events)
        observations = np.stack([frame["obs"] for frame in trace]).astype(np.float32)
        if (
            observations.shape != (len(trace), OBSERVATION)
            or not np.isfinite(observations).all()
        ):
            raise ValueError("Unexpected observation shape or nonfinite observation")
        people.append(
            {
                "seed": int(episode["seed"]),
                "agent": agent,
                "obs": observations,
                "task": tasks,
                "event_step": deadlines,
                "motion": np.asarray(
                    [_moves(actions, i) for i in range(len(trace))], dtype=np.int64
                ),
                "events": np.asarray([task for _, task in events], dtype=np.int64),
            }
        )
    return people
