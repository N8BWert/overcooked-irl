"""Stream human-agent trajectories and verify their environment replay."""

import hashlib
import json
import time
import uuid
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from common.utilities import read_layout_file, read_menu_file
from sb3_contrib import MaskablePPO
from stable_baselines3 import PPO

from ha2.build_intent_vector import build_intent_vector, open_task_models
from ha2.world import World

ACTIONS = ["up", "down", "left", "right", "interact", "toggle", "wait"]


def make_world(config):
    if config.get("action_repeat", 1) != 1:
        raise ValueError(
            "This temporal experiment requires its archived implementation."
        )
    world = World(
        config["layout"],
        config["menu"],
        config["horizon"],
        config.get("feature_version", 1),
        config.get("menu_recipe_mask", False),
        order_mask=config.get("order_action_mask", False),
    )
    world.check_specification(config)
    return world


def environment_description(world, config):
    return {
        "layout_rows": read_layout_file(config["layout"]),
        "menu": read_menu_file(config["menu"]),
        "orders": world.env.config["orders"],
        "object_ids": world.ids,
        "recipes": [
            {
                "result": r.result,
                "ingredients": list(r.ingredients),
                "cook_time": r.cook_time,
            }
            for r in world.recipes
        ],
    }


def manager_observations(world, intent_models=None, intent_feed="both"):
    observations = np.stack([world.manager_obs(agent) for agent in range(2)])
    if intent_models is None:
        return observations
    manager, worker, intent = intent_models
    extra = build_intent_vector(
        world,
        manager=manager,
        worker=worker,
        intent=intent,
        feed=intent_feed,
    )
    return np.concatenate([observations, extra], axis=-1).astype(np.float32)


class CoplaySession:
    """One frozen AI partner; each transition contains the next full state."""

    def __init__(
        self,
        checkpoint,
        data_dir,
        participant,
        human_player,
        tick_ms,
        *,
        source="human_coplay",
        include_intent=False,
    ):
        checkpoint = Path(checkpoint)
        self.config = json.loads(
            (checkpoint / "config.json").read_text(encoding="utf-8")
        )
        hashes = {
            name: hashlib.sha256((checkpoint / name).read_bytes()).hexdigest()
            for name in ("worker.zip", "manager.zip", "config.json")
        }
        if (
            self.config.get("worker_sha256", hashes["worker.zip"])
            != hashes["worker.zip"]
        ):
            raise ValueError(
                "Worker hash differs from the Manager's saved configuration."
            )
        if human_player not in (1, 2) or tick_ms <= 0:
            raise ValueError("Choose human player 1 or 2 and a positive tick interval.")
        self.human, self.ai = human_player - 1, 2 - human_player
        if include_intent and self.config.get("intent_source") != "intent":
            raise ValueError(
                "--include-intent requires intent_source='intent' in the checkpoint config."
            )
        self.intent_models = (
            open_task_models(self.config) if include_intent else None
        )
        self.include_intent = include_intent
        self.worker = PPO.load(checkpoint / "worker", device="cpu")
        self.manager = MaskablePPO.load(checkpoint / "manager", device="cpu")
        self.world = make_world(self.config)
        manager_input = manager_observations(
            self.world, self.intent_models, self.config.get("intent_feed", "both")
        )
        if (
            self.manager.observation_space.shape
            != manager_input[self.ai].shape
            or self.config["tasks"] != self.world.tasks
            or self.manager.action_space.n != len(self.world.tasks)
            or self.worker.action_space.n != len(ACTIONS)
            or self.worker.observation_space.shape
            != self.world.worker_obs(self.ai, self.world.wait).shape
        ):
            self.world.env.close()
            raise ValueError(
                "Checkpoint observations or tasks do not match this environment."
            )
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        self.session_id = f"{stamp}-{uuid.uuid4().hex[:8]}"
        Path(data_dir).mkdir(parents=True, exist_ok=True)
        self.path = Path(data_dir) / f"coplay-{self.session_id}.jsonl"
        self.file = self.path.open("x", encoding="utf-8")
        self.started = time.perf_counter()
        self.episode, self.steps, self.score, self.active = 0, 0, 0.0, False
        self.write(
            {
                "type": "metadata",
                "format_version": 1,
                "session_id": self.session_id,
                "data_source": source,
                "participant": participant,
                "human_agent": self.human,
                "ai_agent": self.ai,
                "include_intent": self.include_intent,
                "tick_ms": tick_ms,
                "checkpoint_config": self.config,
                "checkpoint_sha256": hashes,
                "source_sha256": {
                    name: hashlib.sha256(
                        Path(__file__).with_name(name).read_bytes()
                    ).hexdigest()
                    for name in (
                        "coplay.py",
                        "recording.py",
                        "world.py",
                        "build_intent_vector.py",
                    )
                },
                "manager_inference": self.config.get("manager_inference", "sampled"),
                "worker_inference": "sampled",
                "action_names": ACTIONS,
                "task_names": self.world.tasks,
                "environment": environment_description(self.world, self.config),
                "versions": {
                    name: version(name)
                    for name in (
                        "ha2",
                        "cogrid",
                        "numpy",
                        "torch",
                        "stable-baselines3",
                        "sb3-contrib",
                    )
                },
            }
        )

    def elapsed_ms(self):
        return round((time.perf_counter() - self.started) * 1000, 3)

    def write(self, record):
        self.file.write(json.dumps(record, separators=(",", ":")) + "\n")
        self.file.flush()

    def start(self, seed):
        if self.active:
            raise RuntimeError("Finish the current episode before resetting.")
        torch.manual_seed(seed)
        self.world.reset(seed)
        self.episode += 1
        self.steps, self.score, self.active = 0, 0.0, True
        self.write(
            {
                "type": "reset",
                "episode": self.episode,
                "seed": seed,
                "elapsed_ms": self.elapsed_ms(),
                "state": self.world.env.get_state(),
            }
        )

    def step(self, human_action, human_input):
        if not self.active or human_action not in range(7):
            raise ValueError("An active episode and action in [0, 6] are required.")
        w = self.world
        obs = manager_observations(
            w, self.intent_models, self.config.get("intent_feed", "both")
        )
        masks = np.stack([w.mask(a) for a in range(2)])
        task = int(
            self.manager.predict(
                obs[self.ai],
                deterministic=self.config.get("manager_inference", "sampled")
                == "greedy",
                action_masks=masks[self.ai],
            )[0]
        )
        worker_obs = w.worker_obs(self.ai, task)
        action = int(self.worker.predict(worker_obs, deterministic=False)[0])
        actions = [6, 6]
        actions[self.human] = int(human_action)
        actions[self.ai] = (
            6 if task == w.wait or not w.targets(self.ai, task) else action
        )
        elapsed = self.elapsed_ms()
        _, rewards, terms, truncs, _ = w.step(actions)
        self.steps += 1
        self.score += float(rewards[0])  # Common reward: do not count it twice.
        self.write(
            {
                "type": "transition",
                "episode": self.episode,
                "step": self.steps,
                "elapsed_ms": elapsed,
                "human_input": human_input,
                "manager_observations": obs.tolist(),
                "manager_action_masks": masks.tolist(),
                "ai_task": task,
                "ai_worker_observation": worker_obs.tolist(),
                "actions": actions,
                "rewards": [float(rewards[a]) for a in range(2)],
                "terminated": [bool(terms[a]) for a in range(2)],
                "truncated": [bool(truncs[a]) for a in range(2)],
                "next_state": w.env.get_state(),
            }
        )
        done = any(terms.values()) or any(truncs.values())
        if done:
            self.finish("terminated" if any(terms.values()) else "horizon")
        return done, rewards

    def finish(self, reason):
        if self.active:
            self.write(
                {
                    "type": "episode_end",
                    "episode": self.episode,
                    "reason": reason,
                    "steps": self.steps,
                    "team_return": self.score,
                    "elapsed_ms": self.elapsed_ms(),
                }
            )
            self.active = False

    def close(self, reason="quit"):
        try:
            self.finish(reason)
        finally:
            self.file.close()
            self.world.env.close()


def replay_records(path):
    """Verify recorded actions, inputs, rewards, and full states; no policies needed."""
    world, intent_models, checkpoint_config = None, None, None
    active, steps, score = False, 0, 0.0
    try:
        with Path(path).open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    if not line.endswith("\n") and not stream.read(1):
                        print(
                            "Ignored an incomplete final record; previous transitions are intact."
                        )
                        break
                    raise
                kind = row["type"]
                if kind == "metadata":
                    if world is not None or row["format_version"] != 1:
                        raise ValueError("Invalid recording header.")
                    checkpoint_config = row["checkpoint_config"]
                    world = make_world(checkpoint_config)
                    if (
                        environment_description(world, checkpoint_config)
                        != row["environment"]
                    ):
                        raise ValueError(
                            "Layout, menu, recipes, or object IDs changed since recording."
                        )
                    if row.get("include_intent", False):
                        if checkpoint_config.get("intent_source") != "intent":
                            raise ValueError(
                                "Intent-enabled recording has no intent source in its checkpoint config."
                            )
                        intent_models = open_task_models(checkpoint_config)
                    ai = row["ai_agent"]
                elif world is None:
                    raise ValueError("Recording must begin with metadata.")
                elif kind == "reset":
                    if active:
                        raise ValueError("An episode is missing its end record.")
                    world.reset(row["seed"])
                    world.env.set_state(row["state"])
                    world.floor = world.state.object_type_map == 0
                    world.distances.clear()
                    active, steps, score = True, 0, 0.0
                elif kind == "transition":
                    if not active or row["step"] != steps + 1:
                        raise ValueError("Invalid transition sequence.")
                    obs = manager_observations(
                        world,
                        intent_models,
                        checkpoint_config.get("intent_feed", "both"),
                    ).tolist()
                    masks = [world.mask(a).tolist() for a in range(2)]
                    if (
                        obs != row["manager_observations"]
                        or masks != row["manager_action_masks"]
                    ):
                        raise ValueError(f"Observation mismatch at step {row['step']}.")
                    if (
                        world.worker_obs(ai, row["ai_task"]).tolist()
                        != row["ai_worker_observation"]
                    ):
                        raise ValueError(
                            f"Worker observation mismatch at step {row['step']}."
                        )
                    _, rewards, terms, truncs, _ = world.step(row["actions"])
                    actual = (
                        [float(rewards[a]) for a in range(2)],
                        [bool(terms[a]) for a in range(2)],
                        [bool(truncs[a]) for a in range(2)],
                    )
                    if actual != (row["rewards"], row["terminated"], row["truncated"]):
                        raise ValueError(
                            f"Reward or terminal flag mismatch at step {row['step']}."
                        )
                    if world.env.get_state() != row["next_state"]:
                        raise ValueError(f"State mismatch at step {row['step']}.")
                    steps += 1
                    score += rewards[0]
                elif kind == "episode_end":
                    if (
                        not active
                        or row["steps"] != steps
                        or row["team_return"] != score
                    ):
                        raise ValueError("Episode totals do not match its transitions.")
                    active = False
                elif kind != "pause":
                    raise ValueError(f"Unknown record type: {kind}")
                yield world, row
            if world is None:
                raise ValueError("Empty recording.")
            if active:
                print(
                    "Recording ended without an episode footer; verified its saved prefix."
                )
    finally:
        if world is not None:
            world.env.close()
