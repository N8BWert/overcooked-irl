"""Partner task and next-five-step vector appended to the manager observation."""

import importlib
from pathlib import Path

import numpy as np
import torch
from sb3_contrib import MaskablePPO
from stable_baselines3 import PPO

HORIZON = 5
_PIPELINE = importlib.import_module("cogrid.core.pipeline.step")
_INTERACTIONS = importlib.import_module("cogrid.core.pipeline.interactions")
_PROCESS = _PIPELINE.process_interactions
_RUN = _INTERACTIONS._run_interactions


def build_intent_vector(world, manager=None, worker=None, intent=None):
    """Other chef's task probabilities and next five moves, shape ``(2, 37)``.

    Pass ``manager`` and ``worker`` together, or ``intent`` alone. Each move is
    the probability of up, down, left, and right.
    """
    if intent is not None:
        if manager is not None or worker is not None:
            raise ValueError("Pass the manager and worker, or the intent network.")
        vector = _intent_vector(world, intent)
    elif manager is not None and worker is not None:
        task = _manager_task(world, manager)
        motion = _next_steps(world, worker, task.argmax(axis=1))
        vector = np.concatenate([task, motion], axis=-1)
    else:
        raise ValueError("Pass the manager and worker, or the intent network.")
    return np.asarray(vector, dtype=np.float32)[::-1]


def open_task_models(settings):
    """Load the manager and worker, or the intent network, named by a training job."""
    kind = settings["intent_source"]
    if kind == "ground-truth":
        root = Path(settings["intent_baseline"])
        manager = MaskablePPO.load(root / "manager", device="cpu")
        worker = PPO.load(root / "worker", device="cpu")
        return manager, worker, None
    if kind == "intent":
        from intent_predictor import IntentNet

        saved = torch.load(Path(settings["intent_path"]), map_location="cpu", weights_only=False)
        net = IntentNet(trunk=saved.get("trunk", "ha2"), shared=saved.get("shared", True))
        net.load_state_dict(saved["state_dict"])
        net.eval()
        return None, None, net
    raise ValueError(f"intent source must be ground-truth or intent, got {kind}")


def _manager_task(world, manager):
    observations = np.stack([world.manager_obs(agent) for agent in range(2)])
    masks = np.stack([world.mask(agent) for agent in range(2)])
    tensor, _ = manager.policy.obs_to_tensor(observations)
    distribution = manager.policy.get_distribution(tensor, masks)
    return distribution.distribution.probs.detach().cpu().numpy()


def _intent_vector(world, intent):
    observations = np.stack([world.manager_obs(agent) for agent in range(2)])
    with torch.no_grad():
        if hasattr(intent, "manager_suffix"):
            return intent.manager_suffix(torch.from_numpy(observations), "both")
        task, motion = intent(torch.from_numpy(observations))
        task_p = torch.softmax(task, dim=-1)
        motion_p = torch.softmax(motion, dim=-1).reshape(len(observations), -1)
        return torch.cat((task_p, motion_p), dim=-1).cpu().numpy()


def _worker_probs(worker, observation):
    tensor, _ = worker.policy.obs_to_tensor(observation)
    distribution = worker.policy.get_distribution(tensor)
    return distribution.distribution.probs.detach().cpu().numpy()


def _next_steps(world, worker, chosen):
    """Five move distributions from the worker, without advancing the live game."""
    original = world.env._env_state
    state = original
    rows = []
    seen_process = _PIPELINE.process_interactions
    seen_run = _INTERACTIONS._run_interactions
    _PIPELINE.process_interactions = _PROCESS
    _INTERACTIONS._run_interactions = _RUN
    try:
        for _ in range(HORIZON):
            world.env._env_state = state
            world._cached_state = None
            observations = np.stack(
                [world.worker_obs(agent, int(chosen[agent])) for agent in range(2)]
            )
            full = _worker_probs(worker, observations)
            raw = full[:, :4]
            totals = raw.sum(axis=1, keepdims=True)
            move = np.where(totals > 1e-6, raw / np.maximum(totals, 1e-6), 0.25)
            rows.append(move)
            actions = full.argmax(axis=1).copy()
            for agent in range(2):
                task = int(chosen[agent])
                if task == world.wait or not world.targets(agent, task):
                    actions[agent] = 6
            _, state, _, _, _, _ = world.env._step_fn(
                0, state, {0: int(actions[0]), 1: int(actions[1])}
            )
    finally:
        _PIPELINE.process_interactions = seen_process
        _INTERACTIONS._run_interactions = seen_run
        world.env._env_state = original
        world._cached_state = None
    return np.concatenate(rows, axis=-1)
