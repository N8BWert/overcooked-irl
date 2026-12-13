"""Improve figure label spacing and add a result summary without changing analysis."""

import argparse
import hashlib
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    root = parser.parse_args().root.resolve()
    results_hash = digest(root / "results.json")
    results = json.loads((root / "results.json").read_text(encoding="utf-8"))
    curves = results["learning_curves"]
    conditions = ("baseline", "intent_net_5step")
    colors = {"baseline": "#2878B5", "intent_net_5step": "#238B65"}
    labels = {"baseline": "Baseline", "intent_net_5step": "Five-step IntentNet"}
    x = np.array(curves["additional_a_steps"]) / 1000
    values = {c: np.asarray(curves[c]) for c in conditions}
    means = {c: values[c].mean(0) for c in conditions}
    ordered = sorted(conditions, key=lambda c: means[c][-1])
    offsets = {ordered[0]: -10, ordered[1]: 10}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(13, 8.2))
    grid = fig.add_gridspec(2, 3, height_ratios=(1.15, 1), hspace=.43, wspace=.23)
    average = fig.add_subplot(grid[0, :])
    panels = [fig.add_subplot(grid[1, i]) for i in range(3)]
    fig.subplots_adjust(left=.07, right=.97, top=.87, bottom=.13)
    fig.suptitle("Sampled policies: baseline vs five-step IntentNet", x=.07, ha="left",
                 fontsize=18, fontweight="bold", y=.97)
    fig.text(.07, .925, "A, frozen B and workers sample actions | Frozen five-step predictor | Only A manager is trained", color="#475569")
    lower = min(35, 5 * np.floor(min(v.min() for v in values.values()) / 5) - 5)
    upper = min(100, 5 * np.ceil(max(v.max() for v in values.values()) / 5) + 5)
    for c in conditions:
        mean, sd = means[c], values[c].std(0, ddof=1)
        average.plot(x, mean, "-o", color=colors[c], lw=2.3, label=labels[c])
        average.fill_between(x, mean - sd, mean + sd, color=colors[c], alpha=.12, linewidth=0)
        average.annotate(f"{mean[-1]:.2f}%", (x[-1], mean[-1]), xytext=(8, offsets[c]),
                         textcoords="offset points", color=colors[c], va="center")
        for i, axis in enumerate(panels):
            axis.plot(x, values[c][i], "-o", color=colors[c], lw=1.8, markersize=4)
    for axis in (average, *panels):
        axis.set_xlim(0, 580 if axis is average else 540)
        axis.set_ylim(lower, upper)
        axis.set_xticks(x, ["0", "131", "262", "393", "524"])
        axis.set_xlabel("Additional A-manager steps (thousands)")
        axis.axvline(131.072, color="#94A3B8", linestyle=":")
        axis.grid(axis="y", alpha=.2)
    average.set_ylabel("Order completion (%)")
    average.set_title("Fixed development set: 256 games per checkpoint", loc="left", fontsize=11)
    average.legend(frameon=False, ncol=2, loc="lower right")
    for seed, axis in zip(curves["training_seeds"], panels):
        axis.set_title(f"Training seed {seed}", loc="left", fontsize=11)
    panels[0].set_ylabel("Order completion (%)")
    fig.text(.07, .065, "Bands: SD across three training seeds. Each point uses 128 environment seeds x 2 learner roles; these are development, not final evaluation, scores.", fontsize=9, color="#475569")
    fig.text(.07, .035, "Initial manager: 200,000 steps. Final manager: 724,288 steps. Continuous training RNG streams; learning rate reduced after 131,072 additional steps.", fontsize=9, color="#475569")
    fig.savefig(root / "learning_curves.png", dpi=180, facecolor="white")
    plt.close(fig)
    evaluation = results["evaluation"]
    baseline = 100 * evaluation["conditions"]["baseline"]["completion_rate"]["mean"]
    intent = 100 * evaluation["conditions"]["intent_net_5step"]["completion_rate"]["mean"]
    differences = [r["comparison"]["difference_pp"] for r in evaluation["paired_training_seeds"]]
    positive = sum(value > 0 for value in differences)
    direction = "The direction is not consistent across training seeds." if 0 < positive < len(differences) else "Training-seed generalization remains limited by the three-seed sample."
    summary = (f'<section id="observed-results"><h2>Observed result</h2><p>Independent evaluation: '
               f'baseline <strong>{baseline:.2f}%</strong>, five-step IntentNet <strong>{intent:.2f}%</strong>; '
               f'mean difference <strong>{intent - baseline:+.2f} percentage points</strong>. '
               f'The per-seed differences are {", ".join(f"{v:+.2f}" for v in differences)} percentage points '
               f'for seeds 501, 502 and 503. IntentNet is higher in {positive} of 3 seeds. {direction}</p></section>')
    page = root / "report.html"
    html = page.read_text(encoding="utf-8")
    html = re.sub(r'<section id="observed-results">.*?</section>', "", html, flags=re.DOTALL)
    html = html.replace("<h2>Development learning curves</h2>", summary + "\n<h2>Development learning curves</h2>", 1)
    page.write_text(html, encoding="utf-8")
    assert digest(root / "results.json") == results_hash
    (root / "report_rendering.json").write_text(json.dumps({
        "analysis_sha256": digest(root / "analyze.py"), "renderer_sha256": digest(Path(__file__)),
        "results_sha256_unchanged": results_hash,
        "changes": ["Separate overlapping endpoint labels in the development figure.",
                    "Add a numerical interpretation to the HTML report using existing results."],
        "learning_curves_sha256": digest(root / "learning_curves.png"),
        "report_html_sha256": digest(page)}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"rendered": str(page), "numerical_results_unchanged": True}))


if __name__ == "__main__":
    main()
