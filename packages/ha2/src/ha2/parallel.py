"""Run independent two-player games in processes and flatten their PPO samples."""

import multiprocessing as mp
import traceback

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecEnv

from ha2.training import SelfPlay


def serve(pipe, worker_path, settings):
    torch.set_num_threads(1)
    torch.manual_seed(settings["seed"])
    np.random.seed(settings["seed"])
    env = None
    try:
        worker = PPO.load(worker_path, device="cpu") if worker_path else None
        if settings.get("intent_source"):
            from ha2.build_intent_vector import open_task_models
            from ha2.ha2_intent_training import IntentSelfPlay

            task_manager, motion_worker, intent = open_task_models(settings)
            plain = {k: v for k, v in settings.items() if not k.startswith("intent_")}
            env = IntentSelfPlay(
                manager=task_manager,
                motion_worker=motion_worker,
                intent=intent,
                worker=worker,
                feed=settings.get("intent_feed") or "both",
                **plain,
            )
        else:
            env = SelfPlay(worker=worker, **settings)
        pipe.send((env.observation_space, env.action_space))
        while True:
            command, value = pipe.recv()
            if command == "close":
                break
            if command == "step":
                result = env.step(value)
            elif command == "reset":
                if value is not None:
                    env.seed(value)
                    torch.manual_seed(value)
                    np.random.seed(value)
                result = env.reset()
            elif command == "has":
                result = hasattr(env, value)
            elif command == "get":
                result = getattr(env, value)
            elif command == "set":
                setattr(env, *value)
                result = None
            else:
                name, args, kwargs = value
                result = env.env_method(name, *args, **kwargs)
            pipe.send(result)
    except (EOFError, BrokenPipeError):
        pass
    except Exception:  # noqa: BLE001 - Report child failures to the parent.
        pipe.send(RuntimeError(traceback.format_exc()))
    finally:
        if env is not None:
            env.close()
        pipe.close()


class ParallelSelfPlay(VecEnv):
    def __init__(self, games, worker_path, settings):
        if games < 1:
            raise ValueError("games must be positive")
        self.slots_per_game = 1 if settings.get("fcp_pool") else 2
        self.pipes, self.processes = [], []
        self.waiting = self.closed = False
        context = mp.get_context("spawn")
        try:
            for game in range(games):
                parent, child = context.Pipe()
                options = dict(settings, seed=settings["seed"] + game)
                process = context.Process(
                    target=serve, args=(child, worker_path, options), daemon=True
                )
                process.start()
                child.close()
                self.pipes.append(parent)
                self.processes.append(process)
            spaces = [self.receive(pipe) for pipe in self.pipes]
            super().__init__(self.slots_per_game * games, *spaces[0])
        except BaseException:
            self.close()
            raise

    @staticmethod
    def receive(pipe):
        result = pipe.recv()
        if isinstance(result, Exception):
            raise result
        return result

    def reset(self):
        for game, pipe in enumerate(self.pipes):
            pipe.send(("reset", self._seeds[self.slots_per_game * game]))
        obs = np.concatenate([self.receive(p) for p in self.pipes])
        self._reset_seeds()
        return obs

    def step_async(self, actions):
        for game, pipe in enumerate(self.pipes):
            start = self.slots_per_game * game
            pipe.send(("step", actions[start : start + self.slots_per_game]))
        self.waiting = True

    def step_wait(self):
        results = [self.receive(p) for p in self.pipes]
        self.waiting = False
        obs, rewards, dones, infos = zip(*results)
        return (
            np.concatenate(obs),
            np.concatenate(rewards),
            np.concatenate(dones),
            [i for group in infos for i in group],
        )

    def has_attr(self, name):
        for pipe in self.pipes:
            pipe.send(("has", name))
        values = [self.receive(p) for p in self.pipes]
        return all(values)

    def get_attr(self, name, indices=None):
        for pipe in self.pipes:
            pipe.send(("get", name))
        results = [self.receive(p) for p in self.pipes]
        return [
            results[i // self.slots_per_game] for i in self._get_indices(indices)
        ]

    def set_attr(self, name, value, indices=None):
        games = sorted(
            {i // self.slots_per_game for i in self._get_indices(indices)}
        )
        for game in games:
            self.pipes[game].send(("set", (name, value)))
        for game in games:
            self.receive(self.pipes[game])

    def env_method(self, name, *args, indices=None, **kwargs):
        for pipe in self.pipes:
            pipe.send(("method", (name, args, kwargs)))
        results = [item for pipe in self.pipes for item in self.receive(pipe)]
        return [results[i] for i in self._get_indices(indices)]

    def action_masks(self):
        return np.stack(self.env_method("action_masks"))

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False for _ in self._get_indices(indices)]

    def close(self):
        if self.closed:
            return
        self.closed = True
        for pipe in self.pipes:
            try:
                pipe.send(("close", None))
            except (BrokenPipeError, EOFError, OSError):
                pass
        for process in self.processes:
            process.join(timeout=3)
            if process.is_alive():
                process.terminate()
                process.join(timeout=3)
        for pipe in self.pipes:
            pipe.close()
