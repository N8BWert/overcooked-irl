"""All-sampled frozen-partner PPO comparison with the fixed five-step IntentNet."""

import os
for key, value in {"SDL_VIDEODRIVER": "dummy", "SDL_AUDIODRIVER": "dummy", "PYGAME_HIDE_SUPPORT_PROMPT": "1",
                   "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}.items():
    os.environ.setdefault(key, value)

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import shutil
import subprocess
import sys
import time

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "source"
sys.path[:0] = [str(p) for p in SOURCE.glob("packages/*/src")]

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch
from sb3_contrib import MaskablePPO
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from ha2.world import World
from ha2.evaluation import OrderAudit
from intent_predictor import HORIZON, MOVES, OBSERVATION_VERSION, TASKS, IntentNet
from intent_predictor.samples import LABEL_VERSION, MOTION_VERSION

BASE = SOURCE / "checkpoints/ha2-menu20"
NET = SOURCE / "checkpoints/intentNet/intent.pt"
CFG = json.loads((BASE / "config.json").read_text())
CONDITIONS = ("baseline", "intent_net_5step")
SEEDS = (501, 502, 503)
STEPS, SHORT_STEPS, GAMES, EVAL_WORKERS = 524288, 131072, 16, 8
WIDTH, EXTRA = 254, 37
INFERENCE = {
    "training_learner_manager": "sampled",
    "training_partner_manager": "sampled",
    "evaluation_learner_manager": "sampled",
    "evaluation_partner_manager": "sampled",
    "worker": "sampled",
}
assert HORIZON == 5 and len(TASKS) == 17


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def parameter_digest(module):
    h = hashlib.sha256()
    for name, value in module.state_dict().items():
        h.update(name.encode())
        h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def load_intent():
    saved = torch.load(NET, map_location="cpu", weights_only=True)
    assert saved["horizon"] == 5 and tuple(saved["tasks"]) == TASKS
    assert saved["label_version"] == LABEL_VERSION
    assert saved["motion_version"] == MOTION_VERSION
    assert saved["observation_version"] == OBSERVATION_VERSION
    assert tuple(saved["moves"]) == MOVES and saved["observation"] == WIDTH
    assert digest(NET) == read(ROOT / "source_provenance.json")["intent_checkpoint_sha256"]
    assert tuple(saved["state_dict"]["motion_head.weight"].shape) == (20, 128)
    model = IntentNet(trunk=saved["trunk"], shared=saved["shared"])
    model.load_state_dict(saved["state_dict"], strict=True)
    return model.eval().requires_grad_(False)


def make_world():
    w = World(CFG["layout"], CFG["menu"], CFG["horizon"], CFG["feature_version"],
              CFG["menu_recipe_mask"], order_mask=CFG["order_action_mask"])
    w.check_specification(CFG)
    return w


def cases(split):
    return [tuple(c) for c in read(ROOT / "seed_manifest.json")["evaluation"][split]]


class PartnerEnv(gym.Env):
    """One A transition per joint step; partner B and both workers are frozen."""

    metadata = {"render_modes": []}

    def __init__(self, condition, training_seed=None, rank=0):
        super().__init__()
        assert condition in CONDITIONS
        torch.set_num_threads(1)
        self.condition, self.training_seed, self.rank = condition, training_seed, rank
        self.b = MaskablePPO.load(BASE / "manager.zip", device="cpu")
        self.worker = PPO.load(BASE / "worker.zip", device="cpu")
        self.intent = load_intent() if condition == "intent_net_5step" else None
        for module in (self.b.policy, self.worker.policy):
            module.eval().requires_grad_(False)
        self.w = make_world()
        self.observation_space = spaces.Box(-np.inf, np.inf, (WIDTH + (EXTRA if self.intent is not None else 0),), np.float32)
        self.action_space = spaces.Discrete(17)
        self.episode_index = 0
        self.audit = None
        if training_seed is not None:
            stream = read(ROOT / "seed_manifest.json")["training"][str(training_seed)][rank]
            self.environment_seeds = stream["environment_seeds"]
            torch.manual_seed(stream["worker_rng_seed"])

    def frozen_fingerprints(self):
        modules = {"partner_manager": self.b.policy, "worker": self.worker.policy}
        if self.intent is not None:
            modules["intent_net"] = self.intent
        return {k: parameter_digest(v) for k, v in modules.items()}

    def observe(self):
        base = self.w.manager_obs(self.learner)
        if self.intent is None:
            return base.astype(np.float32)
        # Both observations describe the current state, before either action is executed.
        with torch.no_grad():
            suffix = self.intent.manager_suffix(torch.from_numpy(self.w.manager_obs(self.partner)[None]), "both")[0]
        return np.concatenate((base, suffix)).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if self.audit is not None:
            self.audit.__exit__(None, None, None)
        if self.training_seed is None:
            self.environment_seed, self.learner, worker_seed = map(int, options["case"])
            torch.manual_seed(worker_seed)
        else:
            if self.episode_index and seed is not None:
                raise RuntimeError("A training RNG stream must not restart during continuation.")
            self.environment_seed = self.environment_seeds[self.episode_index]
            self.learner = (self.rank + self.episode_index) % 2
        self.episode_index += 1
        self.partner = 1 - self.learner
        self.w.reset(self.environment_seed)
        self.audit = OrderAudit(self.w)
        self.audit.__enter__()
        self.length = self.both_wait = self.stationary = self.longest_stationary = 0
        self.raw_return = self.shaped_return = 0.0
        self.action_hash = hashlib.sha256()
        return self.observe(), {"environment_seed": self.environment_seed, "learner_role": self.learner}

    def action_masks(self):
        return self.w.mask(self.learner)

    def step(self, action):
        w = self.w
        before_state = w.state
        before = w.potential(CFG["order_shaping"])
        task_b = int(self.b.predict(w.manager_obs(self.partner), deterministic=False, action_masks=w.mask(self.partner))[0])
        tasks = np.zeros(2, dtype=int)
        tasks[self.learner], tasks[self.partner] = int(action), task_b
        assert w.mask(self.learner)[int(action)]
        primitives = self.worker.predict(np.stack([w.worker_obs(a, int(tasks[a])) for a in (0, 1)]), deterministic=False)[0]
        invalid = np.array([not w.targets(a, int(tasks[a])) for a in (0, 1)])
        primitives[(tasks == w.wait) | invalid] = 6
        self.action_hash.update(np.asarray(primitives, dtype=np.uint8).tobytes())
        _, raw, terms, truncs, _ = w.step(primitives)
        terminated, truncated = any(terms.values()), any(truncs.values())
        reward = (float(raw[0]) + CFG["gamma"] * (0 if terminated else w.potential(CFG["order_shaping"]))
                  - before - .005) * CFG["manager_reward_scale"]
        self.length += 1
        self.raw_return += float(raw[0])
        self.shaped_return += reward
        self.both_wait += int((tasks == w.wait).all())
        same = np.array_equal(before_state.agent_pos, w.state.agent_pos) and np.array_equal(before_state.agent_inv, w.state.agent_inv)
        self.stationary = self.stationary + 1 if same else 0
        self.longest_stationary = max(self.longest_stationary, self.stationary)
        info = {}
        if terminated or truncated:
            report = dict(self.audit.report(), environment_seed=self.environment_seed, learner_role=self.learner,
                          team_return=self.raw_return, episode_steps=self.length, both_wait_steps=self.both_wait,
                          longest_joint_stationary_run=self.longest_stationary, primitive_action_sha256=self.action_hash.hexdigest())
            info = {"report": report, "episode": {"r": self.shaped_return, "l": self.length}}
            self.audit.__exit__(None, None, None)
            self.audit = None
        return self.observe(), float(reward), bool(terminated), bool(truncated), info

    def close(self):
        if self.audit is not None:
            self.audit.__exit__(None, None, None)
            self.audit = None
        self.w.env.close()


class ObservationStub(gym.Env):
    observation_space = spaces.Box(-np.inf, np.inf, (WIDTH + EXTRA,), np.float32)
    action_space = spaces.Discrete(17)

    def reset(self, *, seed=None, options=None):
        return np.zeros(WIDTH + EXTRA, np.float32), {}

    def step(self, action):
        return np.zeros(WIDTH + EXTRA, np.float32), 0., False, False, {}


def initialize():
    folder = ROOT / "initial"
    folder.mkdir(exist_ok=True)
    shutil.copyfile(BASE / "manager.zip", folder / "baseline.zip")
    old = MaskablePPO.load(BASE / "manager.zip", device="cpu")
    env = DummyVecEnv([ObservationStub])
    new = MaskablePPO("MlpPolicy", env, n_steps=old.n_steps, batch_size=old.batch_size, n_epochs=old.n_epochs,
                      learning_rate=old.learning_rate, gamma=old.gamma, gae_lambda=old.gae_lambda, ent_coef=old.ent_coef,
                      vf_coef=old.vf_coef, max_grad_norm=old.max_grad_norm, clip_range=old.clip_range,
                      clip_range_vf=old.clip_range_vf, normalize_advantage=old.normalize_advantage,
                      target_kl=old.target_kl, policy_kwargs=copy.deepcopy(old.policy_kwargs), seed=old.seed, device="cpu")
    state = new.policy.state_dict()
    expanded = []
    for name, value in old.policy.state_dict().items():
        if state[name].shape == value.shape:
            state[name].copy_(value)
        else:
            assert value.ndim == 2 and value.shape[1] == WIDTH and state[name].shape == (value.shape[0], WIDTH + EXTRA)
            state[name].zero_()
            state[name][:, :WIDTH].copy_(value)
            expanded.append(name)
    assert len(expanded) == 2
    new.policy.load_state_dict(state)
    optimizer = copy.deepcopy(old.policy.optimizer.state_dict())
    identifiers = [p for group in optimizer["param_groups"] for p in group["params"]]
    for identifier, before, after in zip(identifiers, old.policy.parameters(), new.policy.parameters()):
        if before.shape != after.shape:
            for key, value in optimizer["state"][identifier].items():
                if isinstance(value, torch.Tensor) and value.shape == before.shape:
                    padded = torch.zeros_like(after)
                    padded[:, :WIDTH] = value
                    optimizer["state"][identifier][key] = padded
    new.policy.optimizer.load_state_dict(optimizer)
    new.num_timesteps, new._n_updates = old.num_timesteps, old._n_updates
    assert old.num_timesteps == 200000
    new.save(folder / "intent_net_5step.zip")
    save(folder / "initialization.json", {"original_manager_steps": old.num_timesteps,
         "baseline_observation_width": WIDTH, "intent_observation_width": WIDTH + EXTRA,
         "expanded_layers": expanded, "new_input_weights": "zero", "optimizer": "Original Adam state, zero-padded new input moments",
         "baseline_sha256": digest(folder / "baseline.zip"), "intent_sha256": digest(folder / "intent_net_5step.zip")})
    env.close()


def aggregate(rows):
    arrived, fulfilled = sum(r["arrived_orders"] for r in rows), sum(r["fulfilled_orders"] for r in rows)
    return {"games": len(rows), "environment_seeds": len({r["environment_seed"] for r in rows}),
            "arrived_orders": arrived, "fulfilled_orders": fulfilled, "completion_rate": fulfilled / arrived,
            "mean_deliveries": fulfilled / len(rows), "mean_team_return": float(np.mean([r["team_return"] for r in rows])),
            "mean_a_deliveries": float(np.mean([r["deliveries_by_player"][r["learner_role"]] for r in rows])),
            "mean_b_deliveries": float(np.mean([r["deliveries_by_player"][1-r["learner_role"]] for r in rows])),
            "mean_both_wait_steps": float(np.mean([r["both_wait_steps"] for r in rows])),
            "mean_longest_joint_stationary_run": float(np.mean([r["longest_joint_stationary_run"] for r in rows]))}


def evaluation_init(checkpoint, condition):
    global E_MODEL, E_ENV, E_FROZEN, E_WEIGHTS
    torch.set_num_threads(1)
    E_MODEL = MaskablePPO.load(checkpoint, device="cpu")
    E_MODEL.policy.eval().requires_grad_(False)
    E_ENV = PartnerEnv(condition)
    E_FROZEN, E_WEIGHTS = E_ENV.frozen_fingerprints(), parameter_digest(E_MODEL.policy)


def evaluation_episode(case):
    observation, _ = E_ENV.reset(options={"case": case})
    while True:
        action = E_MODEL.predict(observation, deterministic=False, action_masks=E_ENV.action_masks())[0]
        observation, _, terminated, truncated, info = E_ENV.step(action)
        if terminated or truncated:
            result = dict(info["report"], worker_seed=case[2])
            break
    assert E_ENV.frozen_fingerprints() == E_FROZEN and parameter_digest(E_MODEL.policy) == E_WEIGHTS
    return result


def evaluate(checkpoint, condition, split, destination):
    expected_cases = cases(split)
    if destination.exists():
        result = read(destination)
        assert result["manager_sha256"] == digest(checkpoint)
        assert [(r["environment_seed"], r["learner_role"], r["worker_seed"]) for r in result["episodes"]] == expected_cases
        return result
    started = time.monotonic()
    progress_path = destination.with_suffix(".progress.json")
    save(progress_path, {"state": "evaluating", "split": split, "games_completed": 0,
                        "games_total": len(expected_cases), "updated_at": timestamp()})
    with ProcessPoolExecutor(max_workers=EVAL_WORKERS, mp_context=mp.get_context("spawn"),
                             initializer=evaluation_init, initargs=(str(checkpoint), condition)) as pool:
        rows = []
        for row in pool.map(evaluation_episode, expected_cases, chunksize=1):
            rows.append(row)
            if len(rows) % 16 == 0 or len(rows) == len(expected_cases):
                save(progress_path, {"state": "evaluating", "split": split, "games_completed": len(rows),
                                    "games_total": len(expected_cases), "seconds": time.monotonic()-started,
                                    "updated_at": timestamp()})
    result = {"condition": condition, "split": split, "checkpoint": str(checkpoint), "inference": INFERENCE,
              "manager_sha256": digest(checkpoint), "summary": aggregate(rows), "episodes": rows,
              "seconds": time.monotonic()-started, "frozen_parameters_verified": True}
    save(destination, result)
    save(progress_path, {"state": "completed", "split": split, "games_completed": len(rows),
                        "games_total": len(expected_cases), "seconds": result["seconds"], "updated_at": timestamp()})
    print(json.dumps({"evaluation": split, "condition": condition, "checkpoint": str(checkpoint),
                      "completion_pct": 100*result["summary"]["completion_rate"], "games": len(rows),
                      "seconds": round(result["seconds"], 1)}), flush=True)
    return result


class LearningRate:
    def __call__(self, progress):
        elapsed = (200000 + STEPS) * (1-float(progress)) - 200000
        if elapsed <= SHORT_STEPS:
            return 3e-4
        fraction = np.clip((elapsed-SHORT_STEPS)/(STEPS-SHORT_STEPS), 0., 1.)
        return float(1e-4 + fraction*(3e-5-1e-4))


class TrainingLog(BaseCallback):
    def __init__(self, folder, condition, seed):
        super().__init__()
        self.folder, self.condition, self.seed = folder, condition, seed
        self.saved, self.completed, self.seen = set(), [], set()
        self.started, self.last_print = time.monotonic(), 0

    def _on_step(self):
        rows = [i["report"] for i in self.locals["infos"] if "report" in i]
        if rows:
            with (self.folder / "training_episodes.jsonl").open("a", encoding="utf-8") as out:
                for row in rows:
                    assert row["environment_seed"] not in self.seen, "Training environment seed repeated."
                    self.seen.add(row["environment_seed"])
                    small = {k: v for k, v in row.items() if k not in ("orders", "deliveries_by_recipe")}
                    self.completed.append(small)
                    out.write(json.dumps(small) + "\n")
        return True

    def snapshot(self):
        steps = self.num_timesteps - 200000
        if steps not in (131072, 262144, 393216, 524288) or steps in self.saved:
            return
        folder = self.folder / f"step_{steps:06d}"
        folder.mkdir(exist_ok=False)
        self.model.save(folder / "manager.zip")
        save(folder / "config.json", {"condition": self.condition, "training_seed": self.seed, "additional_a_steps": steps,
             "manager_inference": "sampled", "partner_manager_inference": "sampled", "worker_inference": "sampled",
             "cumulative_a_steps": self.num_timesteps, "frozen_intent_sha256": digest(NET),
             "effective_learning_rate": self.model.policy.optimizer.param_groups[0]["lr"], "target_kl": self.model.target_kl,
             "completed_training_games": len(self.completed), "distinct_completed_environment_seeds": len(self.seen)})
        rng = torch.get_rng_state().clone()
        evaluate(folder / "manager.zip", self.condition, "development", folder / "development.json")
        assert torch.equal(rng, torch.get_rng_state()), "Evaluation changed the learner RNG."
        self.saved.add(steps)

    def _on_rollout_start(self):
        steps = self.num_timesteps - 200000
        self.model.target_kl = None if steps < SHORT_STEPS else .02
        save(self.folder / "progress.json", {"state": "training", "condition": self.condition, "training_seed": self.seed,
             "additional_a_steps": steps, "target_additional_a_steps": STEPS, "cumulative_a_steps": self.num_timesteps,
             "completed_games": len(self.completed), "updated_at": timestamp()})
        if steps:
            metrics = {k: float(v) for k, v in self.model.logger.name_to_value.items()
                       if k.startswith("train/") and isinstance(v, (int, float, np.number))}
            assert all(np.isfinite(v) for v in metrics.values())
            row = {"additional_a_steps": steps, "completed_games": len(self.completed), "seconds": time.monotonic()-self.started, **metrics}
            with (self.folder / "optimization.jsonl").open("a", encoding="utf-8") as out:
                out.write(json.dumps(row) + "\n")
            if steps-self.last_print >= 65536:
                recent = self.completed[-128:]
                print(json.dumps({"training": self.condition, "seed": self.seed, **row,
                                  "recent_training_completion_pct": 100*aggregate(recent)["completion_rate"] if recent else None}), flush=True)
                self.last_print = steps
        self.snapshot()

    def _on_training_end(self):
        self.snapshot()


def env_factory(condition, seed, rank):
    return lambda: PartnerEnv(condition, seed, rank)


def train_job(condition, seed):
    folder = ROOT / condition / f"seed_{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "complete.json").exists():
        return
    initial = ROOT / "initial" / f"{condition}.zip"
    endpoint = folder / "step_524288/manager.zip"
    if not (folder / "training_complete.json").exists():
        assert not list(folder.glob("step_*")), "Partial training requires explicit recovery; do not restart its RNG stream."
        env = SubprocVecEnv([env_factory(condition, seed, rank) for rank in range(GAMES)], start_method="spawn")
        try:
            model = MaskablePPO.load(initial, env=env, device="cpu")
            assert model.n_steps == 256 and model.batch_size == 256 and model.n_epochs == 4
            assert model.gamma == .995 and model.ent_coef == .02
            model.seed = seed
            model.set_random_seed(seed)
            model.learning_rate = LearningRate()
            model._setup_lr_schedule()
            model.target_kl = None
            frozen = env.env_method("frozen_fingerprints")
            callback = TrainingLog(folder, condition, seed)
            model.learn(STEPS, reset_num_timesteps=False, callback=callback)
            assert model.num_timesteps == 724288 and frozen == env.env_method("frozen_fingerprints")
            assert len(callback.completed) == 576 and len(callback.seen) == 576
            if condition == "intent_net_5step":
                norm = sum(float(v[:, WIDTH:].norm()) for v in model.policy.state_dict().values()
                           if v.ndim == 2 and v.shape[1] == WIDTH+EXTRA)
                assert norm > 0
            save(folder / "training_complete.json", {"additional_a_steps": STEPS, "cumulative_a_steps": model.num_timesteps,
                 "completed_games": len(callback.completed), "distinct_environment_seeds": len(callback.seen),
                 "frozen_parameters_verified": True, "initial_sha256": digest(initial), "final_sha256": digest(endpoint)})
        finally:
            env.close()
    for split in ("test", "evaluation"):
        save(folder / "progress.json", {"state": "evaluating", "split": split, "condition": condition, "training_seed": seed,
             "additional_a_steps": STEPS, "target_additional_a_steps": STEPS, "updated_at": timestamp()})
        evaluate(endpoint, condition, split, endpoint.parent / f"{split}.json")
    save(folder / "complete.json", {"condition": condition, "training_seed": seed, "additional_a_steps": STEPS,
         "checkpoint": str(endpoint), "final_evaluation": read(endpoint.parent / "evaluation.json")["summary"]})
    save(folder / "progress.json", {"state": "completed", "condition": condition, "training_seed": seed,
         "additional_a_steps": STEPS, "target_additional_a_steps": STEPS, "updated_at": timestamp()})
    print(json.dumps({"job_complete": condition, "seed": seed}), flush=True)


def setup_protocol():
    assert not (ROOT / "protocol.json").exists(), "Protocol is already fixed."
    evaluation = {}
    reserved = set()
    for index, (split, start, size) in enumerate((("development", 710000, 128), ("test", 720000, 128), ("evaluation", 730000, 256))):
        evaluation[split] = [(s, role, s+role*10000000+index*100000000) for s in range(start, start+size) for role in (0, 1)]
        reserved.update(range(start, start+size))
    training, used = {}, set(reserved)
    for seed in SEEDS:
        training[str(seed)] = []
        for rank in range(GAMES):
            rng = np.random.default_rng(np.random.SeedSequence([20261212, 5, seed, rank]))
            stream = []
            while len(stream) < 128:
                candidate = int(rng.integers(2**31))
                if candidate not in used:
                    used.add(candidate)
                    stream.append(candidate)
            training[str(seed)].append({"rank": rank, "environment_seeds": stream, "worker_rng_seed": int(rng.integers(2**31))})
    save(ROOT / "seed_manifest.json", {"evaluation": evaluation, "training": training,
         "construction": "Independent SeedSequence streams, rejection of duplicates across training runs/ranks and all evaluation splits. Paired arms consume identical streams without phase resets."})
    initialize()
    save(ROOT / "protocol.json", {"conditions": list(CONDITIONS), "training_seeds": list(SEEDS), "additional_a_steps": STEPS,
         "inference": INFERENCE,
         "rng_policy": "Preserve the previous seed manifest and shared PyTorch inference stream. The legacy worker_rng_seed now seeds sampled A/B managers and both workers during evaluation; training child streams sample B and workers, while PPO samples A in the parent process.",
         "previous_experiment": "intent_five_step_teammate_20261212",
         "changed_factor": "Frozen B manager uses sampled actions during training and all evaluations; evaluated A manager also uses sampled actions. Initial weights, optimizer, budgets, schedules, environment, frozen networks and seed streams are unchanged.",
         "default_bundle_seed": 501,
         "publication_rule": "Publish all six fixed endpoints. Default baseline and intent bundles use seed 501, fixed before results, without score-based selection.",
         "initial_a_manager_steps": 200000, "final_a_manager_steps": 724288, "frozen_b_manager_steps": 200000, "frozen_worker_steps": 401408,
         "architecture": {"baseline": "Original 254-input HA2 manager", "intent_net_5step": "Same manager with 37 zero-initialized extra input columns; 291 total inputs"},
         "intent": "Frozen teammate-designated human-trained seed-0 IntentNet from checkpoints/intentNet/intent.pt; current B observation -> 17 task and 5x4 conditional direction probabilities. No future environment simulation.",
         "intent_sha256": digest(NET), "intent_label_version": LABEL_VERSION, "observation_version": OBSERVATION_VERSION,
         "motion_offsets": [0, 1, 2, 3, 4], "environment_reward_masks": "Original strong HA2 menu1, unchanged",
         "environment_order_time_limit": CFG["environment"]["orders"]["time_limit"], "episode_horizon": CFG["horizon"],
         "baseline_manager_sha256": digest(BASE / "manager.zip"), "frozen_worker_sha256": digest(BASE / "worker.zip"),
         "algorithm": "MaskablePPO", "n_steps": 256, "batch_size": 256, "n_epochs": 4, "gamma": .995, "entropy_coefficient": .02,
         "learning_rate": "3e-4 through 131072 steps; 1e-4 linearly down to 3e-5 over the remaining 393216 steps",
         "target_kl": "None for first 131072 steps; 0.02 thereafter", "stopping_rule": "Fixed 524288-step budget, not a convergence claim",
         "evaluation_games": {k: len(v) for k, v in evaluation.items()}, "training_games_per_model": 576,
         "evaluation_environment_seeds": {k: len({row[0] for row in v}) for k, v in evaluation.items()},
         "parallel_training_games": GAMES, "parallel_training_jobs": 2, "evaluation_workers_per_job": EVAL_WORKERS,
         "selection": "Pre-specified final checkpoint. Test and final evaluation occur only after training and are not used to select models.",
         "seed_manifest_sha256": digest(ROOT / "seed_manifest.json"), "runner_sha256": digest(Path(__file__)),
         "analysis_sha256": digest(ROOT / "analyze.py"),
         "source_provenance_sha256": digest(ROOT / "source_provenance.json")})


def preflight():
    if not (ROOT / "protocol.json").exists():
        setup_protocol()
    reference = cases("development")[:2]
    reports = {}
    sampled_calls = {"learner_manager": 0, "partner_manager": 0, "worker": 0}
    def audit_predict(model, label):
        original = model.predict
        def checked(*args, **kwargs):
            assert kwargs.get("deterministic") is False, (label, kwargs)
            sampled_calls[label] += 1
            return original(*args, **kwargs)
        model.predict = checked
    for condition in CONDITIONS:
        evaluation_init(str(ROOT / "initial" / f"{condition}.zip"), condition)
        audit_predict(E_MODEL, "learner_manager")
        audit_predict(E_ENV.b, "partner_manager")
        audit_predict(E_ENV.worker, "worker")
        reports[condition] = []
        for case in reference:
            actual = evaluation_episode(case)
            reports[condition].append(actual)
        E_ENV.close()
    assert [r["primitive_action_sha256"] for r in reports["baseline"]] == [r["primitive_action_sha256"] for r in reports["intent_net_5step"]]
    assert all(count == 3600 for count in sampled_calls.values()), sampled_calls
    intent = load_intent()
    probe = torch.zeros((3, WIDTH))
    rng = torch.get_rng_state().clone()
    with torch.no_grad():
        vector = intent.manager_suffix(probe, "both")
    assert vector.shape == (3, 37) and torch.equal(rng, torch.get_rng_state())
    np.testing.assert_allclose(vector[:, :17].sum(1), 1., atol=1e-6)
    np.testing.assert_allclose(vector[:, 17:].reshape(3, 5, 4).sum(2), 1., atol=1e-6)
    smoke = []
    for condition in CONDITIONS:
        env = SubprocVecEnv([env_factory(condition, 501, rank) for rank in range(2)], start_method="spawn")
        try:
            model = MaskablePPO.load(ROOT / "initial" / f"{condition}.zip", env=env, device="cpu")
            model.set_random_seed(91212)
            before = env.env_method("frozen_fingerprints")
            model.learn(512, reset_num_timesteps=False)
            assert model.num_timesteps == 200512 and before == env.env_method("frozen_fingerprints")
            assert all(torch.isfinite(v).all() for v in model.policy.state_dict().values())
            if condition == "intent_net_5step":
                assert any(float(v[:, WIDTH:].norm()) > 0 for v in model.policy.state_dict().values() if v.ndim == 2 and v.shape[1] == WIDTH+EXTRA)
            smoke.append({"condition": condition, "disposable_smoke_steps": 512, "frozen_parameters_verified": True})
        finally:
            env.close()
    save(ROOT / "checks.json", {"sampled_reference_games_per_arm": 2, "identical_initial_action_sequences": True,
         "sampled_predict_calls_verified": sampled_calls, "inference": INFERENCE,
         "five_direction_distributions_normalized": True, "intent_inference_preserves_rng": True,
         "intent_checkpoint_sha256": digest(NET), "intent_label_version": LABEL_VERSION,
         "environment_order_time_limit": CFG["environment"]["orders"]["time_limit"],
         "smoke_runs": smoke, "formal_starting_checkpoints_unmodified": True})
    print(json.dumps({"preflight": "passed"}), flush=True)


def source_check():
    source = read(ROOT / "source_provenance.json")
    for path, expected in source["source_sha256"].items():
        assert digest(ROOT / path) == expected, path
    protocol = read(ROOT / "protocol.json")
    assert digest(ROOT / "seed_manifest.json") == protocol["seed_manifest_sha256"]
    assert digest(Path(__file__)) == protocol["runner_sha256"]
    assert digest(ROOT / "analyze.py") == protocol["analysis_sha256"]
    assert digest(ROOT / "source_provenance.json") == protocol["source_provenance_sha256"]


def all_jobs():
    source_check()
    assert read(ROOT / "checks.json")["identical_initial_action_sequences"]
    save(ROOT / "run_state.json", {"state": "initial_development_evaluation", "pid": os.getpid(), "updated_at": timestamp()})
    evaluate(ROOT / "initial/baseline.zip", "baseline", "development", ROOT / "initial/development.json")
    pending = [(condition, seed) for seed in SEEDS for condition in CONDITIONS]
    running = []
    while pending or running:
        while pending and len(running) < 2:
            condition, seed = pending.pop(0)
            folder = ROOT / condition / f"seed_{seed}"
            folder.mkdir(parents=True, exist_ok=True)
            if (folder / "complete.json").exists():
                continue
            handle = (folder / "run.log").open("a", encoding="utf-8")
            process = subprocess.Popen([sys.executable, str(Path(__file__)), "job", "--condition", condition, "--seed", str(seed)],
                                       stdout=handle, stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            running.append((process, handle, condition, seed))
            save(ROOT / "run_state.json", {"state": "running", "pid": os.getpid(), "updated_at": timestamp(),
                 "active_jobs": [{"pid": p.pid, "condition": c, "seed": s} for p, _, c, s in running],
                 "pending_jobs": pending})
            print(json.dumps({"started": condition, "seed": seed, "pid": process.pid}), flush=True)
        time.sleep(3)
        for item in list(running):
            process, handle, condition, seed = item
            code = process.poll()
            if code is not None:
                handle.close()
                running.remove(item)
                if code:
                    raise RuntimeError(f"{condition}/{seed} failed; inspect its run.log. Other active jobs can finish independently.")
                result = read(ROOT / condition / f"seed_{seed}/complete.json")
                print(json.dumps({"finished": condition, "seed": seed, "final_completion_pct": 100*result["final_evaluation"]["completion_rate"]}), flush=True)
    for split in ("test", "evaluation"):
        evaluate(ROOT / "initial/baseline.zip", "baseline", split, ROOT / "initial" / f"{split}.json")
    source_check()
    save(ROOT / "complete.json", {"conditions": list(CONDITIONS), "training_seeds": list(SEEDS), "models": 6,
         "additional_a_steps_per_model": STEPS, "total_formal_training_steps": 6*STEPS, "source_hashes_unchanged": True,
         "all_frozen_checks_passed": True})
    print(json.dumps({"experiment_complete": True}), flush=True)
    subprocess.run([sys.executable, str(ROOT / "analyze.py")], check=True)
    save(ROOT / "run_state.json", {"state": "completed", "pid": os.getpid(), "updated_at": timestamp(),
         "report": str(ROOT / "report.html"), "results": str(ROOT / "results.json")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("check", "run", "job"))
    parser.add_argument("--condition", choices=CONDITIONS)
    parser.add_argument("--seed", type=int, default=501)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.mode == "check":
        preflight()
    elif args.mode == "run":
        try:
            all_jobs()
        except Exception as error:
            save(ROOT / "run_state.json", {"state": "failed", "pid": os.getpid(), "updated_at": timestamp(),
                 "error": repr(error)})
            raise
    else:
        train_job(args.condition, args.seed)
