"""PPO environments for HA2 self-play and fictitious co-play."""

import shutil

import numpy as np
from gymnasium import spaces
from sb3_contrib import MaskablePPO
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecEnv

from ha2.world import World


class SelfPlay(VecEnv):
    """Run self-play or train against a frozen FCP partner."""

    def __init__(
        self,
        stage,
        layout="kitchen",
        menu="onion",
        worker=None,
        seed=0,
        curriculum=False,
        feature_version=1,
        recipe_mask=False,
        gamma=0.99,
        reward_scale=1.0,
        order_shaping=False,
        order_mask=False,
        fcp_pool=None,
    ):
        self.world = World(
            layout,
            menu,
            feature_version=feature_version,
            recipe_mask=recipe_mask,
            order_mask=order_mask,
        )
        self.tasks = self.world.tasks
        self.stage, self.worker = stage, worker
        self.fcp_pool = fcp_pool
        if self.fcp_pool and stage != "manager":
            raise ValueError("FCP co-play is only supported for manager training.")
        self.slots_per_game = 1 if self.fcp_pool else 2
        self.learner_agent = 0
        self.partner_worker = None
        self.partner_manager = None
        self.curriculum = curriculum
        self.gamma, self.reward_scale = gamma, reward_scale
        self.order_shaping = order_shaping
        self.rng = np.random.default_rng(seed)
        self.goals = np.zeros(2, dtype=int)
        self.ages = np.zeros(2, dtype=int)
        self.returns = np.zeros(2)
        self.task_counts = np.ones(len(self.world.tasks))
        self.render_mode = None
        self.successes = self.attempts = self.deliveries = 0
        self.deliveries_by_recipe = {r.result: 0 for r in self.world.training_recipes}
        self.reset_game()
        example = self.vector_observe()
        actions = 7 if stage == "worker" else len(self.world.tasks)
        super().__init__(
            self.slots_per_game,
            spaces.Box(-np.inf, np.inf, shape=example.shape[1:], dtype=np.float32),
            spaces.Discrete(actions),
        )

    def sample_task(self, agent):
        valid = self.world.mask(agent).copy()
        valid[-1] = False
        weights = valid / np.sqrt(self.task_counts)
        if weights.sum() == 0:
            return self.world.wait
        task = int(self.rng.choice(len(weights), p=weights / weights.sum()))
        self.task_counts[task] += 1
        return task

    def reset_game(self):
        if self.stage == "worker":
            self.world.worker_start(self.rng)
            self.goals = np.array([self.sample_task(a) for a in range(2)])
        elif self.curriculum:
            self.world.worker_start(self.rng)
        else:
            self.world.reset(seed=int(self.rng.integers(2**31)))
        if self.fcp_pool:
            self.learner_agent = int(self.rng.integers(2))
            entry = self.fcp_pool[int(self.rng.integers(len(self.fcp_pool)))]
            self.partner_worker = PPO.load(entry["worker_checkpoint"], device="cpu")
            self.partner_manager = MaskablePPO.load(
                entry["manager_checkpoint"], device="cpu"
            )
            partner = 1 - self.learner_agent
            if (
                self.partner_manager.observation_space.shape
                != self.world.manager_obs(partner).shape
                or self.partner_manager.action_space.n != len(self.world.tasks)
                or self.partner_worker.observation_space.shape
                != self.world.worker_obs(partner, self.world.wait).shape
                or self.partner_worker.action_space.n != 7
            ):
                raise ValueError(
                    "FCP checkpoint observations or actions do not match this environment."
                )
        self.ages[:] = 0
        self.returns[:] = 0

    def observe(self):
        if self.stage == "worker":
            return np.stack([self.world.worker_obs(a, self.goals[a]) for a in range(2)])
        return np.stack([self.world.manager_obs(a) for a in range(2)])

    def vector_observe(self):
        observations = self.observe()
        if self.fcp_pool:
            return observations[self.learner_agent : self.learner_agent + 1]
        return observations

    def reset(self):
        if hasattr(self, "_seeds") and self._seeds[0] is not None:
            self.rng = np.random.default_rng(self._seeds[0])
            self._reset_seeds()
        self.reset_game()
        return self.vector_observe()

    def step_async(self, actions):
        self.actions = np.asarray(actions, dtype=int).copy()

    def step_wait(self):
        w = self.world
        learner_agent = self.learner_agent
        if self.stage == "manager":
            if self.fcp_pool:
                partner_agent = 1 - learner_agent
                self.goals = np.empty(2, dtype=int)
                self.goals[learner_agent] = self.actions[0]
                partner_task = self.partner_manager.predict(
                    w.manager_obs(partner_agent),
                    deterministic=False,
                    action_masks=w.mask(partner_agent),
                )[0]
                self.goals[partner_agent] = int(np.asarray(partner_task).item())
                primitives = np.empty(2, dtype=int)
                learner_input = w.worker_obs(
                    learner_agent, self.goals[learner_agent]
                )[None, :]
                partner_input = w.worker_obs(
                    partner_agent, self.goals[partner_agent]
                )[None, :]
                primitives[learner_agent] = self.worker.predict(
                    learner_input, deterministic=False
                )[0][0]
                primitives[partner_agent] = self.partner_worker.predict(
                    partner_input, deterministic=False
                )[0][0]
            else:
                self.goals = self.actions.copy()
                inputs = np.stack([w.worker_obs(a, self.goals[a]) for a in range(2)])
                primitives = self.worker.predict(inputs, deterministic=False)[0]
            invalid = [not w.targets(a, self.goals[a]) for a in range(2)]
            primitives[(self.goals == w.wait) | np.asarray(invalid)] = 6
        else:
            primitives = self.actions
        previous = w.state
        goals = [w.targets(a, self.goals[a]) for a in range(2)]
        distances = [w.distance(a, goals[a]) for a in range(2)]
        potential = w.potential(self.order_shaping)
        _, raw, terms, truncs, _ = w.step(primitives)
        completed = np.array(
            [
                w.completed(a, self.goals[a], previous, goals[a], primitives[a])
                for a in range(2)
            ]
        )
        self.ages += 1
        game_done = any(terms.values()) or any(truncs.values())
        infos = [{}, {}]
        if self.stage == "worker":
            progress = np.array(
                [distances[a] - w.distance(a, goals[a]) for a in range(2)]
            )
            wrong = (primitives == 4) & ~completed
            invalid = np.array([not w.targets(a, self.goals[a]) for a in range(2)])
            done = completed | wrong | invalid | (self.ages >= 64)
            rewards = (
                0.3 * progress - 0.01 + completed.astype(float) - wrong.astype(float)
            )
            self.successes += int(completed.sum())
        else:
            # Potential-based shaping gives no net credit for pickup/drop cycles.
            reward = (
                float(raw[0])
                + self.gamma
                * (0 if any(terms.values()) else w.potential(self.order_shaping))
                - potential
                - 0.005
            )
            rewards = np.full(2, reward * self.reward_scale)
            done = np.full(2, game_done)
            self.deliveries += int(raw[0] > 0)
            available = list(previous.extra_state["overcooked.order_recipe"])
            for a in range(2):
                if self.goals[a] == w.wait - 3 and completed[a]:
                    recipe = w.recipe_ids.index(int(previous.agent_inv[a, 0]))
                    if recipe in available:
                        available.remove(recipe)
                        self.deliveries_by_recipe[w.recipes[recipe].result] += 1
        self.returns += rewards
        terminal = self.observe()
        if (self.stage == "worker" or self.curriculum) and int(w.state.time) >= 128:
            game_done = True
            if self.stage == "manager":
                done[:] = True
                truncs = {0: True, 1: True}
        if game_done:
            done[:] = True
        if self.stage == "worker":
            self.attempts += int(done.sum())
        for a in range(2):
            if done[a]:
                infos[a] = {
                    "terminal_observation": terminal[a].copy(),
                    "episode": {"r": float(self.returns[a]), "l": int(self.ages[a])},
                }
                if self.stage == "worker":
                    infos[a].update(
                        skill_success=bool(completed[a]), task=int(self.goals[a])
                    )
                if self.stage == "manager" and truncs[a]:
                    infos[a]["TimeLimit.truncated"] = True
                if not game_done and self.stage == "worker":
                    self.goals[a] = self.sample_task(a)
                    self.ages[a] = 0
                    self.returns[a] = 0
        if game_done:
            self.reset_game()
        obs = self.observe() if done.any() else terminal
        if self.fcp_pool:
            return (
                obs[self.learner_agent : self.learner_agent + 1],
                rewards[learner_agent : learner_agent + 1].astype(np.float32),
                done[learner_agent : learner_agent + 1],
                [infos[learner_agent]],
            )
        return obs, rewards.astype(np.float32), done, infos

    def specification(self):
        return self.world.specification()

    def action_masks(self):
        agents = [self.learner_agent] if self.fcp_pool else range(2)
        return np.stack([self.world.mask(a) for a in agents])

    def close(self):
        self.world.env.close()

    def get_attr(self, name, indices=None):
        return [getattr(self, name) for _ in self._get_indices(indices)]

    def set_attr(self, name, value, indices=None):
        setattr(self, name, value)

    def env_method(self, name, *args, indices=None, **kwargs):
        if name == "action_masks":
            agents = (
                [self.learner_agent]
                if self.fcp_pool
                else self._get_indices(indices)
            )
            return [self.world.mask(a) for a in agents]
        return [
            getattr(self, name)(*args, **kwargs) for _ in self._get_indices(indices)
        ]

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False for _ in self._get_indices(indices)]


class Progress(BaseCallback):
    def __init__(
        self,
        output,
        interval=20000,
        checkpoint_interval=200000,
        initial_timestep=0,
        checkpoint_callback=None,
    ):
        super().__init__()
        self.output, self.interval, self.last = output, interval, 0
        self.checkpoint_interval = checkpoint_interval
        self.last_snapshot = initial_timestep
        self.checkpoint_callback = checkpoint_callback

    def _on_step(self):
        if self.num_timesteps - self.last >= self.interval:
            env = self.training_env
            slots_per_game = getattr(env, "slots_per_game", 2)
            successes = sum(env.get_attr("successes")[::slots_per_game])
            attempts = sum(env.get_attr("attempts")[::slots_per_game])
            deliveries = sum(env.get_attr("deliveries")[::slots_per_game])
            print(
                f"steps={self.num_timesteps} worker_success={successes}/{attempts} "
                f"delivery_events={deliveries}",
                flush=True,
            )
            self.model.save(self.output)
            self.last = self.num_timesteps

        if self.num_timesteps - self.last_snapshot >= self.checkpoint_interval:
            snapshot = self.output.parent / "snapshots" / str(self.num_timesteps)
            snapshot.mkdir(parents=True, exist_ok=True)
            self.model.save(self.output)
            checkpoint_files = ["worker.zip", "config.json"]
            if self.output.name == "manager":
                checkpoint_files.append("manager.zip")
            for name in checkpoint_files:
                shutil.copy2(self.output.parent / name, snapshot / name)
            self.last_snapshot = self.num_timesteps
            if self.checkpoint_callback is not None:
                self.checkpoint_callback(snapshot)
        return True
