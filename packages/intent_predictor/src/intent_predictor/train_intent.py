"""Train the intent network on recorded human games."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn

from intent_predictor import HORIZON, MOVES, OBSERVATION, TASKS, IntentNet
from intent_predictor.samples import collect


def parse_args():
    parser = argparse.ArgumentParser(description="Train the intent network on human games.")
    parser.add_argument("--data", type=Path, default=Path("trajectories"))
    parser.add_argument("--output", type=Path, default=Path("checkpoints/intent-human"))
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def stack_people(people):
    return (
        np.concatenate([person["obs"] for person in people]),
        np.concatenate([person["task"] for person in people]),
        np.concatenate([person["motion"] for person in people]),
    )


def class_weights(tasks):
    counts = np.maximum(np.bincount(tasks, minlength=len(TASKS)).astype(np.float32), 1)
    weights = np.minimum(counts.sum() / (len(TASKS) * counts), 10)
    return weights / weights.mean()


def run_epoch(net, data, weights, optimizer, size, rng):
    obs, task, motion_ids = data
    training = optimizer is not None
    net.train(training)
    loss_sum = correct = total = 0
    motion_correct = motion_count = 0
    order = rng.permutation(len(obs))
    with torch.enable_grad() if training else torch.no_grad():
        for start in range(0, len(obs), size):
            index = order[start : start + size]
            logits, motion = net(torch.from_numpy(obs[index]))
            target_task = torch.from_numpy(task[index])
            task_loss = nn.functional.cross_entropy(logits, target_task, weight=weights)
            flat_target = torch.from_numpy(motion_ids[index]).reshape(-1)
            valid = flat_target >= 0
            flat_logits = motion.reshape(-1, len(MOVES))
            if bool(valid.any()):
                motion_loss = nn.functional.cross_entropy(flat_logits[valid], flat_target[valid])
            else:
                motion_loss = logits.sum() * 0
            loss = task_loss + motion_loss
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            count = len(index)
            total += count
            loss_sum += float(loss.detach()) * count
            correct += int((logits.argmax(-1) == target_task).sum())
            if bool(valid.any()):
                motion_correct += int((flat_logits.argmax(-1)[valid] == flat_target[valid]).sum())
                motion_count += int(valid.sum())
    return loss_sum / total, correct / total, motion_correct / max(motion_count, 1)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    people = collect(args.data)
    hold_seed = max(person["seed"] for person in people)
    training = [person for person in people if person["seed"] != hold_seed]
    held_out = [person for person in people if person["seed"] == hold_seed]
    print(f"{len(training)} people for training, holding out seed {hold_seed}")
    train, val = stack_people(training), stack_people(held_out)
    if train[0].shape[1] != OBSERVATION:
        raise RuntimeError(f"Manager observation is {train[0].shape[1]}, expected {OBSERVATION}")
    counts = np.bincount(train[1], minlength=len(TASKS))
    for name, count in zip(TASKS, counts):
        print(f"  {name:<18} {int(count)}")
    weights = torch.tensor(class_weights(train[1]))
    net = IntentNet(trunk=args.trunk)
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr)
    best_score, best_epoch, waited = -1.0, 0, 0
    best_state, best_metrics = deepcopy(net.state_dict()), None
    for epoch in range(1, args.epochs + 1):
        trained = run_epoch(net, train, weights, optimizer, args.batch, rng)
        held = run_epoch(net, val, weights, None, args.batch, np.random.default_rng(0))
        print(
            f"epoch {epoch:2d}  train task {trained[1]:.3f} motion {trained[2]:.3f}"
            f"  held-out task {held[1]:.3f} motion {held[2]:.3f}  loss {trained[0]:.3f}"
        )
        if held[1] > best_score:
            best_score, best_epoch, waited = held[1], epoch, 0
            best_state = deepcopy(net.state_dict())
            best_metrics = {
                "train_loss": trained[0],
                "train_task": trained[1],
                "train_motion": trained[2],
                "held_out_loss": held[0],
                "held_out_task": held[1],
                "held_out_motion": held[2],
            }
        else:
            waited += 1
            if waited >= args.patience:
                break
    net.load_state_dict(best_state)
    args.output.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": best_state,
            "trunk": args.trunk,
            "shared": True,
            "source": "human",
            "held_out_seed": hold_seed,
            "epoch": best_epoch,
            "tasks": TASKS,
            "moves": MOVES,
            "motion": "categorical",
            "horizon": HORIZON,
        },
        args.output / "intent.pt",
    )
    members = [
        {"seed": person["seed"], "agent": person["agent"]}
        for person in training
    ] + [
        {"seed": person["seed"], "agent": person["agent"], "held_out": True}
        for person in held_out
    ]
    report = {
        "source": "human",
        "people": len(training),
        "held_out_seed": hold_seed,
        "epoch": best_epoch,
        "trunk": args.trunk,
        "task_counts": {name: int(count) for name, count in zip(TASKS, counts)},
        "members": members,
        **best_metrics,
    }
    (args.output / "train.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"saved {args.output / 'intent.pt'} from epoch {best_epoch}: "
        f"held-out task {best_metrics['held_out_task']:.3f}, "
        f"motion {best_metrics['held_out_motion']:.3f}"
    )


if __name__ == "__main__":
    main()
