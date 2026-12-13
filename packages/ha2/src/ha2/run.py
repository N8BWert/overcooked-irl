"""Train, evaluate, and watch the same saved hierarchical policies."""

import argparse
import hashlib
import importlib.metadata
import json
import time
from pathlib import Path

import numpy as np
import torch
from fcp.history import parse_history_file
from sb3_contrib import MaskablePPO
from stable_baselines3 import PPO

from ha2.evaluation import OrderAudit
from ha2.parallel import ParallelSelfPlay
from ha2.training import Progress, SelfPlay
from ha2.world import World


def save_report(path, report):
    if path.exists():
        path = path.with_stem(f"{path.stem}_{time.time_ns()}")
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return path


def load_fcp_pool(path):
    entries = parse_history_file(str(path))
    if not entries:
        raise ValueError(f"FCP checkpoint pool is empty: {path}")
    pool = []
    for index, entry in enumerate(entries, start=1):
        worker = Path(entry.worker_checkpoint).expanduser().resolve()
        manager = Path(entry.manager_checkpoint).expanduser().resolve()
        if not worker.is_file():
            raise FileNotFoundError(
                f"FCP pool entry {index} worker checkpoint does not exist: {worker}"
            )
        if not manager.is_file():
            raise FileNotFoundError(
                f"FCP pool entry {index} manager checkpoint does not exist: {manager}"
            )
        pool.append(
            {
                "worker_checkpoint": str(worker),
                "manager_checkpoint": str(manager),
            }
        )
    return pool


def manager_checkpoints(output):
    checkpoints = []
    initial = output / "initial"
    if (initial / "manager.zip").is_file():
        checkpoints.append(initial)

    snapshots = output / "snapshots"
    if snapshots.is_dir():
        checkpoints.extend(
            sorted(
                (
                    path
                    for path in snapshots.iterdir()
                    if path.is_dir() and (path / "manager.zip").is_file()
                ),
                key=lambda path: (
                    (0, int(path.name)) if path.name.isdigit() else (1, path.name)
                ),
            )
        )

    if (output / "manager.zip").is_file():
        checkpoints.append(output)

    if not checkpoints:
        raise FileNotFoundError(
            f"No manager checkpoints found under {output} (expected manager.zip, "
            "initial/manager.zip, or snapshots/<step>/manager.zip)."
        )
    return checkpoints


def train(args):
    if args.checkpoint_every <= 0:
        raise ValueError("--checkpoint-every must be a positive number of steps.")
    if args.evaluate_checkpoints and args.checkpoint_eval_episodes <= 0:
        raise ValueError("--checkpoint-eval-episodes must be a positive number.")
    if args.evaluate_checkpoints and args.stage != "manager":
        raise ValueError("--evaluate-checkpoints is only available for manager training.")
    if args.fcp_pool and args.stage != "manager":
        raise ValueError("--fcp-pool is only available for manager training.")

    fcp_pool_path = (
        Path(args.fcp_pool).expanduser().resolve() if args.fcp_pool else None
    )
    fcp_pool = load_fcp_pool(fcp_pool_path) if fcp_pool_path else None
    fcp_pool_metadata = (
        {"file": str(fcp_pool_path), "entries": fcp_pool} if fcp_pool else None
    )
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    config_path = output / "config.json"
    path = output / args.stage
    if not args.resume and path.with_suffix(".zip").exists():
        raise ValueError("Checkpoint exists; use --resume or a new output directory.")
    feature_version = 3
    recipe_mask = True
    order_mask = args.order_mask
    order_shaping = args.order_shaping
    gamma = 0.995 if args.stage == "manager" else 0.99
    reward_scale = 0.05 if args.stage == "manager" else 1.0
    if config_path.exists() and (args.resume or args.stage == "manager"):
        previous = json.loads(config_path.read_text(encoding="utf-8"))
        if previous.get("action_repeat", 1) != 1:
            raise ValueError(
                "This temporal experiment requires its archived implementation."
            )
        if args.resume:
            if previous.get("fcp_pool") != fcp_pool_metadata:
                raise ValueError(
                    "The FCP pool differs from the saved training configuration."
                )
            order_mask = previous.get("order_action_mask", False)
            order_shaping = previous.get("order_shaping", False)
            gamma = previous.get("gamma", 0.99)
            reward_scale = previous.get("manager_reward_scale", 1.0)
        feature_version = previous.get("feature_version", 1)
        recipe_mask = previous.get("menu_recipe_mask", feature_version >= 2)
        if args.stage == "manager" and previous.get("worker_sha256"):
            actual = hashlib.sha256((output / "worker.zip").read_bytes()).hexdigest()
            if actual != previous["worker_sha256"]:
                raise ValueError("The Worker changed after training this Manager.")
        if (previous["layout"], previous["menu"]) != (args.layout, args.menu):
            raise ValueError(
                "Checkpoint layout/menu differs; use a new output directory."
            )
    if args.stage == "worker" and (output / "manager.zip").exists():
        raise ValueError(
            "Use a new output directory to retrain the worker; this manager requires its fixed worker."
        )
    settings = {
        "stage": args.stage,
        "layout": args.layout,
        "menu": args.menu,
        "seed": args.seed,
        "curriculum": args.curriculum,
        "feature_version": feature_version,
        "recipe_mask": recipe_mask,
        "order_mask": order_mask,
        "gamma": gamma,
        "reward_scale": reward_scale,
        "order_shaping": order_shaping,
        "fcp_pool": fcp_pool,
    }
    worker_path = (
        str((output / "worker.zip").resolve()) if args.stage == "manager" else None
    )
    if args.games > 1:
        env = ParallelSelfPlay(args.games, worker_path, settings)
    else:
        worker = PPO.load(worker_path, device="cpu") if worker_path else None
        env = SelfPlay(worker=worker, **settings)
    specification = env.env_method("specification")[0]
    if config_path.exists():
        saved = json.loads(config_path.read_text(encoding="utf-8")).get("environment")
        if saved is not None and saved != specification:
            env.close()
            raise ValueError(
                "Environment differs from the saved training configuration."
            )
    try:
        def evaluate_checkpoint(checkpoint_output):
            print(f"Evaluating manager checkpoint: {checkpoint_output}", flush=True)
            evaluate(
                argparse.Namespace(
                    output=checkpoint_output,
                    seed=args.seed,
                    worker_only=False,
                    deterministic_worker=args.deterministic_worker,
                    render=False,
                    stochastic=args.stochastic,
                    episodes=args.checkpoint_eval_episodes,
                )
            )

        algorithm = PPO if args.stage == "worker" else MaskablePPO
        if args.resume:
            model = algorithm.load(path, env=env, device="cpu")
            model.seed = args.seed
            model.set_random_seed(args.seed)
            if args.entropy_coef is not None:
                model.ent_coef = args.entropy_coef
        else:
            model = algorithm(
                "MlpPolicy",
                env,
                n_steps=args.rollout_steps,
                batch_size=256,
                n_epochs=4,
                learning_rate=3e-4,
                gamma=gamma,
                gae_lambda=0.95,
                ent_coef=0.01 if args.entropy_coef is None else args.entropy_coef,
                policy_kwargs={"net_arch": [args.hidden_size, args.hidden_size]},
                seed=args.seed,
                device="cpu",
                verbose=0,
            )
        metadata = {
            "layout": args.layout,
            "menu": args.menu,
            "horizon": 900,
            "observation": "full-state structured features and path distances",
            "tasks": env.get_attr("tasks")[0],
            "environment": specification,
            "parallel_games": args.games,
            "shared_parameters": True,
            "fcp": fcp_pool is not None,
            "fcp_pool": fcp_pool_metadata,
            "cogrid_version": importlib.metadata.version("cogrid"),
            "gamma": model.gamma,
            "entropy_coefficient": model.ent_coef,
            "manager_reward_scale": reward_scale,
            "order_shaping": order_shaping,
            "manager_inference": "sampled",
            "worker_inference": "sampled",
            "task_rules": "plate demand; fallback wait"
            + (
                "; active-order compatibility and duplicate-delivery reservation"
                if order_mask
                else ""
            ),
            "feature_version": feature_version,
            "menu_recipe_mask": recipe_mask,
            "order_action_mask": order_mask,
        }
        if worker_path:
            metadata["worker_sha256"] = hashlib.sha256(
                Path(worker_path).read_bytes()
            ).hexdigest()
        (output / "config.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )
        print(
            f"Training {args.stage}: {args.steps} agent transitions, "
            + (
                "against a randomly sampled FCP partner."
                if fcp_pool
                else "shared-policy self-play."
            ),
            flush=True,
        )
        if args.stage == "manager" and not args.resume:
            import shutil

            initial = output / "initial"
            initial.mkdir(exist_ok=True)
            model.save(initial / "manager")
            for name in ("worker.zip", "config.json"):
                shutil.copy2(output / name, initial / name)
            if args.evaluate_checkpoints:
                evaluate_checkpoint(initial)
        started = time.monotonic()
        progress = Progress(
            path,
            checkpoint_interval=args.checkpoint_every,
            initial_timestep=model.num_timesteps,
            checkpoint_callback=(
                evaluate_checkpoint if args.evaluate_checkpoints else None
            ),
        )
        model.learn(
            args.steps,
            callback=progress,
            reset_num_timesteps=not args.resume,
        )
        model.save(path)
        metadata["worker_sha256"] = hashlib.sha256(
            (output / "worker.zip").read_bytes()
        ).hexdigest()
        config_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        if (
            args.evaluate_checkpoints
            and progress.last_snapshot != model.num_timesteps
        ):
            evaluate_checkpoint(output)
        with (output / "training_history.jsonl").open("a", encoding="utf-8") as log:
            log.write(
                json.dumps(
                    {
                        "stage": args.stage,
                        "seed": args.seed,
                        "curriculum": args.curriculum,
                        "menu_recipe_mask": recipe_mask,
                        "practice_orders": bool(args.curriculum and recipe_mask),
                        "resume": args.resume,
                        "initialization": "resume" if args.resume else "random",
                        "model_steps": model.num_timesteps,
                        "seconds": time.monotonic() - started,
                    }
                )
                + "\n"
            )
        print(f"Saved {path}.zip in {time.monotonic() - started:.1f}s", flush=True)
    finally:
        env.close()


def evaluate(args):
    output = Path(args.output)
    if getattr(args, "evaluate_checkpoints", False):
        if args.worker_only:
            raise ValueError("--evaluate-checkpoints requires Manager evaluation.")
        checkpoints = manager_checkpoints(output)
        for checkpoint in checkpoints:
            relative_checkpoint = checkpoint.relative_to(output)
            label = (
                "final"
                if relative_checkpoint == Path(".")
                else relative_checkpoint.as_posix()
            )
            print(f"Evaluating manager checkpoint {label}", flush=True)
            checkpoint_args = argparse.Namespace(**vars(args))
            checkpoint_args.evaluate_checkpoints = False
            checkpoint_args.manager_checkpoint = checkpoint / "manager"
            checkpoint_args.report_directory = checkpoint
            checkpoint_args.checkpoint_label = label
            evaluate(checkpoint_args)
        return

    config = json.loads((output / "config.json").read_text(encoding="utf-8"))
    if config.get("action_repeat", 1) != 1:
        raise ValueError(
            "This temporal experiment requires its archived implementation."
        )
    if (
        "worker_sha256" in config
        and hashlib.sha256((output / "worker.zip").read_bytes()).hexdigest()
        != config["worker_sha256"]
    ):
        raise ValueError("The worker checkpoint changed after training this manager.")
    worker = PPO.load(output / "worker", device="cpu")
    if args.worker_only:
        env = SelfPlay(
            "worker",
            config["layout"],
            config["menu"],
            seed=args.seed,
            feature_version=config.get("feature_version", 1),
            recipe_mask=config.get("menu_recipe_mask", False),
        )
        env.world.check_specification(config)
        obs = env.reset()
        counts = {name: [0, 0] for name in env.world.tasks}
        for _ in range(args.steps // 2):
            actions = worker.predict(obs, deterministic=args.deterministic_worker)[0]
            obs, _, _, infos = env.step(actions)
            for info in infos:
                if "task" in info:
                    row = counts[env.world.tasks[info["task"]]]
                    row[0] += int(info["skill_success"])
                    row[1] += 1
        report = {
            "attempts": env.attempts,
            "successes": env.successes,
            "success_rate": env.successes / max(env.attempts, 1),
            "per_task_successes_trials": counts,
        }
        save_report(output / f"worker_evaluation_{args.seed}.json", report)
        print(json.dumps(report), flush=True)
        env.close()
        return
    manager = MaskablePPO.load(
        getattr(args, "manager_checkpoint", output / "manager"),
        device="cpu",
    )
    w = World(
        config["layout"],
        config["menu"],
        config["horizon"],
        config.get("feature_version", 1),
        config.get("menu_recipe_mask", False),
        order_mask=config.get("order_action_mask", False),
    )
    w.check_specification(config)
    reports = []
    screen = clock = None
    if args.render:
        import pygame
        from common.ui_utilities import draw_orders

        pygame.init()
        w.env.render_mode = "rgb_array"
        w.env._sync_objects_from_state()
        h, width = w.env.get_full_render().shape[:2]
        screen = pygame.display.set_mode((width * 2, h * 2 + 144))
        pygame.display.set_caption("HA2 Self-Play")
        clock = pygame.time.Clock()
    with OrderAudit(w) as audit:
        for seed in range(args.seed, args.seed + args.episodes):
            torch.manual_seed(seed)
            w.reset(seed)
            audit.reset()
            score, deliveries = 0.0, [0, 0]
            for step in range(config["horizon"]):
                inputs = np.stack([w.manager_obs(a) for a in range(2)])
                masks = np.stack([w.mask(a) for a in range(2)])
                tasks = manager.predict(
                    inputs, deterministic=not args.stochastic, action_masks=masks
                )[0]
                primitive = worker.predict(
                    np.stack([w.worker_obs(a, tasks[a]) for a in range(2)]),
                    deterministic=args.deterministic_worker,
                )[0]
                invalid = np.array([not w.targets(a, tasks[a]) for a in range(2)])
                primitive[(tasks == w.wait) | invalid] = 6
                _, rewards, terms, truncs, _ = w.step(primitive)
                score += rewards[0]
                deliveries = audit.players
                if args.render:
                    for event in pygame.event.get():
                        if event.type == pygame.QUIT:
                            pygame.quit()
                            return
                    image = w.env.get_full_render()
                    surface = pygame.surfarray.make_surface(image.swapaxes(0, 1))
                    screen.fill((24, 24, 24))
                    screen.blit(pygame.transform.scale_by(surface, 2), (0, 144))
                    draw_orders(
                        screen,
                        w.env,
                        [r.result for r in w.recipes],
                        time_limit=w.env.config["orders"]["time_limit"],
                    )
                    font = pygame.font.Font(None, 22)
                    for a in range(2):
                        label = f"Player {a + 1}: {w.tasks[tasks[a]]} | Delivered: {deliveries[a]}"
                        screen.blit(
                            font.render(label, True, (245, 245, 245)), (8, 68 + a * 24)
                        )
                    label = (
                        f"Seed: {seed} | Step: {step + 1} | Team return: {score:.0f}"
                    )
                    screen.blit(font.render(label, True, (245, 245, 245)), (8, 116))
                    pygame.display.flip()
                    clock.tick(args.fps)
                if any(terms.values()) or any(truncs.values()):
                    break
            report = {
                "seed": seed,
                "manager_inference": "sampled" if args.stochastic else "greedy",
                "worker_inference": "greedy"
                if args.deterministic_worker
                else "sampled",
                "steps": step + 1,
                "team_return": score,
                **audit.report(),
            }
            if hasattr(args, "checkpoint_label"):
                report["manager_checkpoint"] = args.checkpoint_label
            reports.append(report)
            print(json.dumps(report), flush=True)
    suffix = "_sampled" if args.stochastic else ""
    report_directory = Path(getattr(args, "report_directory", output))
    report_path = report_directory / f"evaluation_{args.seed}{suffix}.json"
    save_report(report_path, reports)
    w.env.close()
    if args.render:
        pygame.quit()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["train", "evaluate"])
    parser.add_argument("--stage", choices=["worker", "manager"], default="worker")
    parser.add_argument("--layout", default="kitchen")
    parser.add_argument("--menu", default="onion")
    parser.add_argument("--output", default="checkpoints/ha2-menu20")
    parser.add_argument("--steps", type=int, default=100000)
    parser.add_argument(
        "--fcp-pool",
        help="JSON file of FCP HistoryEntry checkpoints for manager co-play training",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=200000,
        help="Save numbered checkpoint snapshots every N training steps (default: 200000)",
    )
    parser.add_argument(
        "--evaluate-checkpoints",
        action="store_true",
        help="Evaluate all manager checkpoints in the output directory using its final worker",
    )
    parser.add_argument(
        "--checkpoint-eval-episodes",
        type=int,
        default=5,
        help="Evaluation episodes per manager checkpoint (default: 5)",
    )
    parser.add_argument(
        "--games", type=int, default=1, help="Independent parallel self-play games"
    )
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--rollout-steps", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--order-mask",
        action="store_true",
        help="Restrict ingredients and deliveries to active orders",
    )
    parser.add_argument(
        "--order-shaping",
        type=int,
        choices=[0, 1, 2],
        default=0,
        help="Manager potential: 0=ingredient progress, 1=order progress, 2=order and serving progress",
    )
    parser.add_argument(
        "--entropy-coef",
        type=float,
        help="PPO exploration bonus; resumes inherit the saved value",
    )
    parser.add_argument(
        "--curriculum",
        action="store_true",
        help="Practice manager on randomized intermediate states",
    )
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--worker-only", action="store_true")
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--fps", type=int, default=10)
    manager_inference = parser.add_mutually_exclusive_group()
    manager_inference.add_argument(
        "--stochastic", action="store_true", default=True,
        help="Sample manager decisions (default)",
    )
    manager_inference.add_argument(
        "--deterministic-manager", dest="stochastic", action="store_false",
        help="Use argmax manager decisions for an explicit greedy comparison",
    )
    parser.add_argument(
        "--deterministic-worker",
        action="store_true",
        help="Use argmax worker actions (may deadlock in narrow passages)",
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.command == "train":
        train(args)
    else:
        if args.fcp_pool:
            parser.error("--fcp-pool is only available with manager training.")
        evaluate(args)


if __name__ == "__main__":
    main()
