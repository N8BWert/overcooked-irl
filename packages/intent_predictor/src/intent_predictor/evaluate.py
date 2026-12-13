"""Reload one saved IntentNet and reproduce metrics without updating weights."""

import argparse
import json
from pathlib import Path

import torch

from intent_predictor import HORIZON, MOVES, OBSERVATION_VERSION, TASKS, IntentNet
from intent_predictor.artifacts import text_sha256
from intent_predictor.protocol import partition, stack, write_json
from intent_predictor.samples import LABEL_VERSION, MOTION_VERSION, collect
from intent_predictor.train_intent import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("trajectories"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoint", type=Path, help="Explicit checkpoint path")
    parser.add_argument(
        "--split", choices=("train", "validation", "test"), default="test"
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    saved = torch.load(
        args.checkpoint or args.experiment / f"seed_{args.seed}" / "intent.pt",
        map_location="cpu",
        weights_only=True,
    )
    if saved.get("horizon") != HORIZON or tuple(saved.get("moves", ())) != MOVES:
        raise ValueError(
            "Expected a five-step four-direction checkpoint; train with the current code"
        )
    if saved.get("observation_version") != OBSERVATION_VERSION:
        raise ValueError("Checkpoint uses a different observation definition")
    manifest_path = args.experiment / "splits.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if saved["split_manifest_sha256"] != text_sha256(manifest_path.read_bytes()):
        raise ValueError("Checkpoint and split manifest do not match")
    if (
        saved["dataset_sha256"] != manifest["dataset_sha256"]
        or tuple(saved["tasks"]) != TASKS
    ):
        raise ValueError("Checkpoint dataset or class mapping does not match")
    if (
        saved["label_version"] != LABEL_VERSION
        or saved["motion_version"] != MOTION_VERSION
    ):
        raise ValueError("Checkpoint uses a different label definition")
    groups = partition(collect(args.data), manifest)
    net = IntentNet(
        trunk=saved["trunk"], shared=saved["shared"], observation=saved["observation"]
    )
    net.load_state_dict(saved["state_dict"])
    result, _, _ = evaluate(net, stack(groups[args.split]))
    if args.output:
        if args.output.exists():
            raise FileExistsError(args.output)
        write_json(args.output, result)
    print(
        json.dumps(
            {
                key: result[key]
                for key in ("support", "accuracy", "macro_f1", "motion_accuracy")
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
