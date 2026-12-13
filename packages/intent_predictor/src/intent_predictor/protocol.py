"""Dataset provenance, disjoint session splits, and classification metrics."""

import hashlib
import json
from pathlib import Path

import numpy as np

from intent_predictor import HORIZON, OBSERVATION_VERSION, TASKS
from intent_predictor.artifacts import TEXT_HASH_VERSION
from intent_predictor.samples import (
    LABEL_VERSION,
    MOTION_VERSION,
    REPLAY_ORDER_TIME_LIMIT,
)


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def fingerprint(people):
    sources = sorted({(p["source_file"], p["source_sha256"]) for p in people})
    return hashlib.sha256(json.dumps(sources).encode()).hexdigest()


def make_split(people, seed=42, validation_fraction=0.2, test_fraction=0.2):
    """Keep whole files and repeated environment seeds in the same partition."""
    files = sorted({p["source_file"] for p in people})
    parent = {name: name for name in files}

    def find(name):
        while parent[name] != name:
            parent[name] = parent[parent[name]]
            name = parent[name]
        return name

    first = {}
    for person in people:
        key = (person["layout"], person["menu"], person["seed"])
        name = person["source_file"]
        if key in first:
            parent[find(name)] = find(first[key])
        first[key] = name
    groups = {}
    for name in files:
        groups.setdefault(find(name), []).append(name)
    groups = sorted(groups.values())
    if len(groups) < 3:
        raise ValueError("At least three independent session groups are needed")
    if not (0 < validation_fraction < 1 and 0 < test_fraction < 1):
        raise ValueError("Validation and test fractions must be between zero and one")
    n_val = max(1, round(len(groups) * validation_fraction))
    n_test = max(1, round(len(groups) * test_fraction))
    n_train = len(groups) - n_val - n_test
    if n_train < 1:
        raise ValueError("The requested split leaves no training groups")
    shuffled = [groups[i] for i in np.random.default_rng(seed).permutation(len(groups))]
    partitions = {
        "train": shuffled[:n_train],
        "validation": shuffled[n_train : n_train + n_val],
        "test": shuffled[n_train + n_val :],
    }
    assignment = {
        file: split
        for split, batches in partitions.items()
        for batch in batches
        for file in batch
    }
    records = [
        {
            "episode_id": p["episode_id"],
            "source_file": p["source_file"],
            "source_sha256": p["source_sha256"],
            "episode_sha256": p["episode_sha256"],
            "layout": p["layout"],
            "menu": p["menu"],
            "seed": p["seed"],
            "agent": p["agent"],
            "frames": len(p["obs"]),
            "split": assignment[p["source_file"]],
        }
        for p in people
    ]
    return {
        "schema_version": 2,
        "text_hash_version": TEXT_HASH_VERSION,
        "split_seed": seed,
        "dataset_sha256": fingerprint(people),
        "label_version": LABEL_VERSION,
        "observation_version": OBSERVATION_VERSION,
        "motion_version": MOTION_VERSION,
        "horizon": HORIZON,
        "replay_order_time_limit": REPLAY_ORDER_TIME_LIMIT,
        "grouping": "source file plus shared layout/menu/seed",
        "groups": partitions,
        "members": records,
    }


def partition(people, manifest):
    if (
        manifest.get("schema_version") != 2
        or manifest.get("text_hash_version") != TEXT_HASH_VERSION
    ):
        raise ValueError("Unsupported split manifest hashing version")
    if manifest["dataset_sha256"] != fingerprint(people):
        raise ValueError("Dataset differs from the locked split manifest")
    if (
        manifest["label_version"] != LABEL_VERSION
        or manifest["motion_version"] != MOTION_VERSION
        or manifest.get("horizon") != HORIZON
    ):
        raise ValueError("Label definitions differ from the split manifest")
    if manifest.get("replay_order_time_limit") != REPLAY_ORDER_TIME_LIMIT:
        raise ValueError("Order deadline differs from the recorded-game replay")
    if manifest.get("observation_version") != OBSERVATION_VERSION:
        raise ValueError("Observation definition differs from the split manifest")
    membership = {
        (m["episode_id"], m["agent"]): m["split"] for m in manifest["members"]
    }
    actual = {(p["episode_id"], p["agent"]) for p in people}
    if set(membership) != actual or len(membership) != len(people):
        raise ValueError("Split membership does not match the dataset")
    result = {name: [] for name in ("train", "validation", "test")}
    seen_files, seen_seeds = {}, {}
    for p in people:
        split = membership[p["episode_id"], p["agent"]]
        if split not in result:
            raise ValueError(f"Invalid partition: {split}")
        for seen, key in (
            (seen_files, p["source_file"]),
            (seen_seeds, (p["layout"], p["menu"], p["seed"])),
        ):
            if key in seen and seen[key] != split:
                raise ValueError("Session or environment seed crosses data partitions")
            seen[key] = split
        result[split].append(p)
    if any(not group for group in result.values()):
        raise ValueError("Every partition must contain at least one trajectory")
    return result


def stack(people):
    return {
        key: np.concatenate([p[key] for p in people])
        for key in ("obs", "task", "motion")
    }


def classification(target, prediction, labels=TASKS):
    target, prediction = np.asarray(target), np.asarray(prediction)
    valid = target >= 0
    target, prediction = target[valid], prediction[valid]
    count = len(labels)
    confusion = np.zeros((count, count), dtype=np.int64)
    np.add.at(confusion, (target, prediction), 1)
    support, predicted = confusion.sum(1), confusion.sum(0)
    tp = np.diag(confusion)
    precision = np.divide(tp, predicted, out=np.zeros(count), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros(count), where=support > 0)
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros(count),
        where=(precision + recall) > 0,
    )
    present = support > 0
    return {
        "support": int(support.sum()),
        "excluded_unknown": int((~valid).sum()),
        "accuracy": float(tp.sum() / max(support.sum(), 1)),
        "macro_f1": float(f1[present].mean()) if present.any() else 0.0,
        "macro_f1_all_classes": float(f1.mean()),
        "balanced_accuracy": float(recall[present].mean()) if present.any() else 0.0,
        "weighted_f1": float((f1 * support).sum() / max(support.sum(), 1)),
        "macro_labels": [labels[i] for i in np.flatnonzero(present)],
        "per_class": {
            name: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, name in enumerate(labels)
        },
        "confusion_matrix": confusion.tolist(),
    }


def describe(people):
    data = stack(people)
    known = data["task"] >= 0
    counts = np.bincount(data["task"][known], minlength=len(TASKS))
    events = np.bincount(
        np.concatenate([p["events"] for p in people]), minlength=len(TASKS)
    )
    lead = np.concatenate(
        [(p["event_step"] - np.arange(len(p["task"])))[p["task"] >= 0] for p in people]
    )
    return {
        "sessions": len({p["source_file"] for p in people}),
        "episodes": len({p["episode_id"] for p in people}),
        "player_trajectories": len(people),
        "frames": len(data["task"]),
        "labeled_task_frames": int(known.sum()),
        "unknown_task_frames": int((~known).sum()),
        "task_counts": dict(zip(TASKS, counts.tolist())),
        "recognized_events": dict(zip(TASKS, events.tolist())),
        "motion_labeled_fraction": float((data["motion"] >= 0).mean()),
        "event_lead_steps": {
            "median": float(np.median(lead)),
            "p95": float(np.percentile(lead, 95)),
            "max": int(lead.max()),
        }
        if len(lead)
        else None,
        "observation_width": data["obs"].shape[1],
    }
