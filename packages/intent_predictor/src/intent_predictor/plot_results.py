"""Render the saved supervised experiment as static research figures."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    args = parser.parse_args()
    root = args.experiment
    summary = json.loads((root / "summary.json").read_text())
    data = json.loads((root / "dataset_summary.json").read_text())
    tasks = tuple(data["all"]["task_counts"])
    runs = [
        json.loads((root / f"seed_{seed}" / "metrics.json").read_text())
        for seed in summary["training_seeds"]
    ]
    destination = root / "figures"
    destination.mkdir(exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.dpi": 170,
        }
    )
    colors = ["#2463A6", "#E58A34", "#3B8C6E"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), constrained_layout=True)
    for index, seed in enumerate(summary["training_seeds"]):
        with (root / f"seed_{seed}" / "history.csv").open() as stream:
            history = list(csv.DictReader(stream))
        epoch = [int(row["epoch"]) for row in history]
        for ax, key, title in zip(
            axes, ("accuracy", "macro_f1"), ("Task accuracy", "Task macro-F1")
        ):
            color = colors[index % len(colors)]
            ax.plot(
                epoch,
                [float(r[f"train_{key}"]) for r in history],
                color=color,
                alpha=0.45,
                linestyle="--",
            )
            ax.plot(
                epoch,
                [float(r[f"validation_{key}"]) for r in history],
                color=color,
                label=f"Seed {seed}",
            )
            ax.set(xlabel="Epoch", ylabel=title, ylim=(0, 1), title=title)
            ax.grid(alpha=0.15)
    axes[1].legend(frameon=False)
    fig.suptitle("IntentNet learning curves | solid: validation; dashed: training")
    fig.savefig(destination / "learning_curves.png")
    plt.close(fig)

    test = [r["splits"]["test"] for r in runs]
    support = np.asarray([test[0]["per_class"][name]["support"] for name in tasks])
    f1 = np.asarray([[r["per_class"][name]["f1"] for name in tasks] for r in test])
    present = support > 0
    names = [name for name, keep in zip(tasks, present) if keep]
    fig, ax = plt.subplots(figsize=(9, 6.5), constrained_layout=True)
    y = np.arange(len(names))
    ax.barh(
        y,
        f1.mean(0)[present],
        xerr=f1.std(0, ddof=1 if len(runs) > 1 else 0)[present],
        color=colors[0],
        alpha=0.85,
        capsize=3,
    )
    ax.set_yticks(
        y, [f"{name}  (n={int(n)})" for name, n in zip(names, support[present])]
    )
    ax.invert_yaxis()
    spread = f1.std(0, ddof=1 if len(runs) > 1 else 0)[present]
    means = f1.mean(0)[present]
    ax.set(
        xlim=(
            min(0, float((means - spread).min())) - 0.02,
            max(1, float((means + spread).max())) + 0.02,
        ),
        xticks=np.linspace(0, 1, 6),
        xlabel="Test F1: mean and sample SD across training seeds",
        title="IntentNet per-class performance against heuristic labels",
    )
    ax.grid(axis="x", alpha=0.15)
    fig.savefig(destination / "test_per_class_f1.png")
    plt.close(fig)

    matrix = np.sum([r["confusion_matrix"] for r in test], axis=0).astype(float)
    matrix = np.divide(
        matrix,
        matrix.sum(1, keepdims=True),
        out=np.zeros_like(matrix),
        where=matrix.sum(1, keepdims=True) > 0,
    )
    fig, ax = plt.subplots(figsize=(10, 8.2), constrained_layout=True)
    im = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(tasks)), tasks, rotation=70, ha="right")
    ax.set_yticks(range(len(tasks)), tasks)
    ax.set(
        xlabel="Predicted task",
        ylabel="Heuristic target",
        title="Test confusion matrix | row-normalized across training seeds",
    )
    fig.colorbar(im, ax=ax, shrink=0.75, label="Fraction within target class")
    fig.savefig(destination / "test_confusion_matrix.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 4.5), constrained_layout=True)
    x = np.arange(len(tasks))
    for index, split in enumerate(("train", "validation", "test")):
        counts = [data["splits"][split]["task_counts"][name] for name in tasks]
        ax.bar(
            x + (index - 1) * 0.25, counts, width=0.25, label=split, color=colors[index]
        )
    ax.set_xticks(x, tasks, rotation=55, ha="right")
    ax.set(
        ylabel="Labeled player time steps",
        title="Task label support by disjoint session split",
    )
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.15)
    fig.savefig(destination / "label_support.png")
    plt.close(fig)
    print(f"Saved four figures to {destination}")


if __name__ == "__main__":
    main()
