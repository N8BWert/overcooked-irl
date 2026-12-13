"""Reproducible supervised IntentNet training with a locked, grouped test set."""

import argparse
import csv
import importlib.metadata
import json
import platform
import subprocess
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn

from intent_predictor import (
    HORIZON,
    MOVES,
    OBSERVATION,
    OBSERVATION_VERSION,
    TASKS,
    TRUNKS,
    IntentNet,
)
from intent_predictor.artifacts import text_sha256
from intent_predictor.protocol import (
    classification,
    describe,
    make_split,
    partition,
    stack,
    write_json,
)
from intent_predictor.samples import LABEL_VERSION, collect, motion_version


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("trajectories"))
    parser.add_argument(
        "--output", type=Path, default=Path("experiments/intent_net_supervised")
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--trunk", choices=tuple(TRUNKS), default="ha2")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        help="Independent training seeds on the same split",
    )
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument(
        "--split-manifest", type=Path, help="Reuse an existing, hash-checked split"
    )
    parser.add_argument("--motion-weight", type=float, default=1.0)
    parser.add_argument(
        "--horizon",
        type=int,
        default=HORIZON,
        help="Direction steps. 1 is the current action; 5 is the next five frames",
    )
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args(argv)
    if (
        min(args.epochs, args.patience, args.batch, args.threads, args.horizon) < 1
        or args.lr <= 0
        or args.motion_weight < 0
    ):
        parser.error(
            "Counts and learning rate must be positive; motion weight must be nonnegative"
        )
    if len(set(args.seeds or [args.seed])) != len(args.seeds or [args.seed]):
        parser.error("Training seeds must be unique")
    return args


def class_weights(tasks):
    """Fit class weights using labeled training targets only."""
    counts = np.bincount(tasks[tasks >= 0], minlength=len(TASKS)).astype(np.float32)
    present = counts > 0
    if not present.any():
        raise ValueError("No labeled training targets")
    weights = np.zeros_like(counts)
    weights[present] = np.minimum(counts.sum() / (present.sum() * counts[present]), 10)
    weights[present] /= weights[present].mean()
    return weights


def train_epoch(net, data, weights, optimizer, size, rng, motion_weight):
    net.train()
    order = rng.permutation(len(data["obs"]))
    for start in range(0, len(order), size):
        index = order[start : start + size]
        logits, motion = net(torch.from_numpy(data["obs"][index]))
        target = torch.from_numpy(data["task"][index])
        valid = target >= 0
        task_loss = (
            nn.functional.cross_entropy(logits[valid], target[valid], weight=weights)
            if valid.any()
            else logits.sum() * 0
        )
        target_motion = torch.from_numpy(data["motion"][index]).reshape(-1)
        moving = target_motion >= 0
        motion_loss = (
            nn.functional.cross_entropy(
                motion.reshape(-1, len(MOVES))[moving], target_motion[moving]
            )
            if moving.any()
            else motion.sum() * 0
        )
        loss = task_loss + motion_weight * motion_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()


def predict(net, data, batch=1024):
    net.eval()
    tasks, motions = [], []
    with torch.inference_mode():
        for start in range(0, len(data["obs"]), batch):
            task, motion = net(torch.from_numpy(data["obs"][start : start + batch]))
            tasks.append(task.numpy())
            motions.append(motion.numpy())
    return np.concatenate(tasks), np.concatenate(motions)


def evaluate(net, data, batch=1024):
    task, motion = predict(net, data, batch)
    if motion.shape[:-1] != data["motion"].shape:
        raise ValueError("Model and target motion horizons differ")
    result = classification(data["task"], task.argmax(-1))
    known = data["task"] >= 0
    result["task_nll"] = (
        float(
            nn.functional.cross_entropy(
                torch.from_numpy(task[known]), torch.from_numpy(data["task"][known])
            )
        )
        if known.any()
        else None
    )
    moving = data["motion"] >= 0
    matches = motion.argmax(-1) == data["motion"]
    result["motion_accuracy"] = float(matches[moving].mean()) if moving.any() else None
    result["motion_support"] = int(moving.sum())
    result["motion_accuracy_by_offset"] = [
        float(matches[:, i][moving[:, i]].mean()) if moving[:, i].any() else None
        for i in range(data["motion"].shape[1])
    ]
    return result, task, motion


def write_predictions(path, people, logits):
    probabilities = torch.softmax(torch.from_numpy(logits), dim=-1).numpy()
    predictions = logits.argmax(-1)
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "episode_id",
                "agent",
                "step",
                "target",
                "prediction",
                "confidence",
                "target_event_step",
                "scored",
            ]
        )
        offset = 0
        for person in people:
            for step, target in enumerate(person["task"]):
                pred = int(predictions[offset])
                writer.writerow(
                    [
                        person["episode_id"],
                        person["agent"],
                        step,
                        TASKS[target] if target >= 0 else "unknown",
                        TASKS[pred],
                        float(probabilities[offset, pred]),
                        int(person["event_step"][step]),
                        int(target >= 0),
                    ]
                )
                offset += 1


def per_episode(people, predictions):
    grouped, offset = {}, 0
    for person in people:
        length = len(person["task"])
        record = grouped.setdefault(
            person["episode_id"], {"target": [], "prediction": []}
        )
        record["target"].extend(person["task"].tolist())
        record["prediction"].extend(predictions[offset : offset + length].tolist())
        offset += length
    return {
        episode: classification(
            np.asarray(row["target"]), np.asarray(row["prediction"])
        )
        for episode, row in grouped.items()
    }


def provenance():
    root = Path(__file__).resolve().parents[4]

    def git(*args):
        try:
            return subprocess.check_output(
                ["git", "-C", str(root), *args], text=True
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    sources = {}
    for name in ("intent_predictor", "ha2", "layouts"):
        folder = root / "packages" / name / "src" / name
        for path in sorted(folder.glob("*.py")):
            sources[path.relative_to(root).as_posix()] = text_sha256(path.read_bytes())
    return {
        "git_commit": git("rev-parse", "HEAD"),
        "git_branch": git("branch", "--show-current"),
        "working_tree_dirty": bool(git("status", "--porcelain")),
        "python": platform.python_version(),
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("numpy", "torch", "cogrid")
        },
        "source_sha256": sources,
    }


def run_seed(args, seed, groups, manifest):
    folder = args.output / f"seed_{seed}"
    folder.mkdir()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    train, validation = stack(groups["train"]), stack(groups["validation"])
    weights = torch.from_numpy(class_weights(train["task"]))
    net = IntentNet(trunk=args.trunk, horizon=args.horizon)
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr)
    history, best_state = [], None
    best_score, best_epoch, waited = -1.0, 0, 0
    for epoch in range(1, args.epochs + 1):
        train_epoch(net, train, weights, optimizer, args.batch, rng, args.motion_weight)
        train_metrics, _, _ = evaluate(net, train)
        val_metrics, _, _ = evaluate(net, validation)
        history.append(
            {
                "epoch": epoch,
                **{
                    f"{split}_{key}": metrics[key]
                    for split, metrics in (
                        ("train", train_metrics),
                        ("validation", val_metrics),
                    )
                    for key in ("task_nll", "accuracy", "macro_f1", "motion_accuracy")
                },
            }
        )
        if val_metrics["macro_f1"] > best_score + 1e-12:
            best_score, best_epoch, waited = val_metrics["macro_f1"], epoch, 0
            best_state = deepcopy(net.state_dict())
        else:
            waited += 1
        if epoch == 1 or epoch % 10 == 0 or waited >= args.patience:
            print(
                f"seed {seed} epoch {epoch:3d}: train accuracy={train_metrics['accuracy']:.3f}, validation accuracy={val_metrics['accuracy']:.3f}, validation macro-F1={val_metrics['macro_f1']:.3f}",
                flush=True,
            )
        if waited >= args.patience:
            break
    net.load_state_dict(best_state)
    checkpoint = {
        "state_dict": best_state,
        "trunk": args.trunk,
        "shared": True,
        "observation": OBSERVATION,
        "observation_version": OBSERVATION_VERSION,
        "source": "human",
        "seed": seed,
        "epoch": best_epoch,
        "tasks": TASKS,
        "moves": MOVES,
        "horizon": args.horizon,
        "label_version": LABEL_VERSION,
        "motion_version": motion_version(args.horizon),
        "dataset_sha256": manifest["dataset_sha256"],
        "split_manifest_sha256": text_sha256(
            (args.output / "splits.json").read_bytes()
        ),
    }
    torch.save(checkpoint, folder / "intent.pt")
    # Test labels enter evaluation only after model selection is finished.
    metrics = {
        "seed": seed,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "selection_metric": "validation macro_f1 on supported classes",
        "class_weights": weights.tolist(),
        "splits": {},
    }
    for split, people in groups.items():
        data = stack(people)
        scores, logits, _ = evaluate(net, data)
        metrics["splits"][split] = scores
        if split == "test":
            metrics["test_per_episode"] = per_episode(people, logits.argmax(-1))
            write_predictions(folder / "test_predictions.csv", people, logits)
    write_json(folder / "metrics.json", metrics)
    with (folder / "history.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    print(
        f"seed {seed} selected epoch {best_epoch}: TEST accuracy={metrics['splits']['test']['accuracy']:.4f}, macro-F1={metrics['splits']['test']['macro_f1']:.4f}",
        flush=True,
    )
    return metrics


def main(argv=None):
    args = parse_args(argv)
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(
            f"Refusing to overwrite existing experiment: {args.output}"
        )
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    people = collect(args.data, horizon=args.horizon)
    manifest = (
        json.loads(args.split_manifest.read_text(encoding="utf-8"))
        if args.split_manifest
        else make_split(
            people, args.split_seed, args.validation_fraction, args.test_fraction
        )
    )
    groups = partition(people, manifest)
    for split, members in groups.items():
        if not (stack(members)["task"] >= 0).any():
            raise ValueError(f"No labeled tasks in {split}")
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "splits.json", manifest)
    write_json(
        args.output / "dataset_summary.json",
        {
            "all": describe(people),
            "splits": {name: describe(group) for name, group in groups.items()},
            "limitations": [
                "Heuristic targets are not independently verified human intentions.",
                "IntentNet labels prioritize items; Manager tasks retain original overlapping counter targets.",
                "Plan changes and unrecognized floor placements can affect next-event segment labels.",
                "Replay validates recorded positions, not unavailable original inventory/order snapshots.",
                "No participant IDs are available; sessions are not distinct participants.",
                "Unknown episode tails are excluded; there is no verified wait target.",
            ],
        },
    )
    options = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    write_json(
        args.output / "config.json",
        {
            "arguments": options,
            "provenance": provenance(),
            "selection": "validation macro-F1; test evaluated after selection only",
            "device": "cpu",
            "observation_version": OBSERVATION_VERSION,
            "label_version": LABEL_VERSION,
            "motion_version": motion_version(args.horizon),
        },
    )
    seeds = args.seeds or [args.seed]
    print(
        "Locked split:",
        {name: len({p["episode_id"] for p in group}) for name, group in groups.items()},
        flush=True,
    )
    results = [run_seed(args, seed, groups, manifest) for seed in seeds]
    train = stack(groups["train"])
    majority = int(
        np.bincount(train["task"][train["task"] >= 0], minlength=len(TASKS)).argmax()
    )
    baseline = {
        name: classification(
            stack(group)["task"], np.full(len(stack(group)["task"]), majority)
        )
        for name, group in groups.items()
    }
    summary = {
        "training_seeds": seeds,
        "selection": "Each seed selects its epoch on validation only; no seed is selected by test score.",
        "uncertainty": "Standard deviation across training seeds on one fixed split, not a population confidence interval.",
        "baseline": {
            "name": "training-majority-class",
            "task": TASKS[majority],
            "splits": baseline,
        },
        "results": [],
        "aggregate": {},
    }
    for result in results:
        summary["results"].append(
            {
                "seed": result["seed"],
                "best_epoch": result["best_epoch"],
                **{
                    f"{split}_{key}": result["splits"][split][key]
                    for split in groups
                    for key in ("accuracy", "macro_f1", "motion_accuracy")
                },
            }
        )
    for split in groups:
        summary["aggregate"][split] = {}
        for key in ("accuracy", "macro_f1", "balanced_accuracy", "motion_accuracy"):
            values = np.asarray([r["splits"][split][key] for r in results], dtype=float)
            summary["aggregate"][split][key] = {
                "mean": float(values.mean()),
                "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            }
    write_json(args.output / "summary.json", summary)
    with (args.output / "results.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary["results"][0]))
        writer.writeheader()
        writer.writerows(summary["results"])
    print(json.dumps(summary["aggregate"]["test"], indent=2), flush=True)


if __name__ == "__main__":
    main()
