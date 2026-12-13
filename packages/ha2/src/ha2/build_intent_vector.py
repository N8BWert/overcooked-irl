"""Partner task and five-step directions appended to the manager observation."""

import importlib
from pathlib import Path, PureWindowsPath

import numpy as np
import torch
from sb3_contrib import MaskablePPO
from stable_baselines3 import PPO

HORIZON = 5
_PIPELINE = importlib.import_module("cogrid.core.pipeline.step")
_INTERACTIONS = importlib.import_module("cogrid.core.pipeline.interactions")
_PROCESS = _PIPELINE.process_interactions
_RUN = _INTERACTIONS._run_interactions


def build_intent_vector(world, manager=None, worker=None, intent=None, feed="both"):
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
    vector = np.asarray(vector, dtype=np.float32)
    if vector.shape != (2, 17 + HORIZON * 4):
        raise ValueError("Expected two 37-value task and five-step direction vectors")
    if feed == "task":
        vector = vector[..., :17]
    elif feed == "motion":
        vector = vector[..., 17:]
    elif feed != "both":
        raise ValueError(f"feed must be task, motion, or both, got {feed}")
    return vector[::-1]


def open_task_models(settings):
    """Load the manager and worker, or the intent network, named by a training job."""
    kind = settings["intent_source"]
    if kind == "ground-truth":
        root = Path(settings["intent_baseline"])
        manager = MaskablePPO.load(root / "manager", device="cpu")
        worker = PPO.load(root / "worker", device="cpu")
        return manager, worker, None
    if kind == "intent":
        from intent_predictor import MOVES, OBSERVATION_VERSION, TASKS, IntentNet
        from intent_predictor.samples import LABEL_VERSION, MOTION_VERSION

        if not settings.get("intent_path"):
            raise ValueError(
                "Set --intent-path to a trained five-step IntentNet checkpoint"
            )
        saved = torch.load(
            _resolve_intent_path(settings["intent_path"]),
            map_location="cpu",
            weights_only=True,
        )
        if saved.get("horizon") != HORIZON or tuple(saved.get("moves", ())) != MOVES:
            raise ValueError(
                "Expected a five-step four-direction checkpoint; train with the current code"
            )
        if (
            tuple(saved.get("tasks", ())) != TASKS
            or saved.get("label_version") != LABEL_VERSION
            or saved.get("motion_version") != MOTION_VERSION
        ):
            raise ValueError(
                "IntentNet checkpoint uses a different task or label definition; "
                "retrain with the current item-priority rules"
            )
        if saved.get("observation_version") != OBSERVATION_VERSION:
            raise ValueError(
                "IntentNet checkpoint uses a different observation definition; "
                "retrain with the original Manager features"
            )
        net = IntentNet(
            trunk=saved.get("trunk", "ha2"),
            shared=saved.get("shared", True),
        )
        net.load_state_dict(saved["state_dict"])
        net.eval()
        return None, None, net
    raise ValueError(f"intent source must be ground-truth or intent, got {kind}")


def _resolve_intent_path(value):
    path = Path(value).expanduser()
    if path.is_file():
        return path

    windows_path = PureWindowsPath(str(value))
    if windows_path.is_absolute():
        parts = windows_path.parts[1:]
        for start in range(len(parts)):
            candidate = Path.cwd().joinpath(*parts[start:])
            if candidate.is_file():
                return candidate
    raise FileNotFoundError(f"IntentNet checkpoint not found: {value}")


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
            rows.append(np.where(totals > 1e-6, raw / np.maximum(totals, 1e-6), 0.25))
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
