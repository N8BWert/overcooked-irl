"""Summarize the two pre-specified conditions without selecting test winners."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
CONDITIONS = ("baseline", "intent_net_5step")
SEEDS = (501, 502, 503)
STEPS = (0, 131072, 262144, 393216, 524288)
LABELS = {"baseline": "Baseline", "intent_net_5step": "Five-step IntentNet"}
COLORS = {"baseline": "#2878B5", "intent_net_5step": "#238B65"}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(name, data):
    (ROOT / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def report(condition, seed, steps, split):
    folder = ROOT / condition / f"seed_{seed}" / f"step_{steps:06d}" if steps else ROOT / "initial"
    return read(folder / f"{split}.json")


def paired_difference(baseline, intent):
    keys = ("environment_seed", "learner_role", "worker_seed")
    assert [tuple(r[k] for k in keys) for r in baseline["episodes"]] == [tuple(r[k] for k in keys) for r in intent["episodes"]]
    seeds = sorted({r["environment_seed"] for r in baseline["episodes"]})
    def counts(result):
        return np.array([[sum(r[k] for r in result["episodes"] if r["environment_seed"] == seed)
                          for k in ("fulfilled_orders", "arrived_orders")] for seed in seeds])
    a, b = counts(baseline), counts(intent)
    draws = np.random.default_rng(912125).integers(len(seeds), size=(10000, len(seeds)))
    aa, bb = a[draws].sum(1), b[draws].sum(1)
    differences = 100*(bb[:, 0]/bb[:, 1]-aa[:, 0]/aa[:, 1])
    return {"difference_pp": 100*(b[:, 0].sum()/b[:, 1].sum()-a[:, 0].sum()/a[:, 1].sum()),
            "environment_cluster_ci95_pp": np.quantile(differences, [.025, .975]).tolist(),
            "environment_seed_clusters": len(seeds), "bootstrap_resamples": 10000}


def summarize_split(split):
    rows, episodes = [], []
    for seed in SEEDS:
        results = {c: report(c, seed, 524288, split) for c in CONDITIONS}
        rows.append({"training_seed": seed, **{c: results[c]["summary"] for c in CONDITIONS},
                     "comparison": paired_difference(results["baseline"], results["intent_net_5step"])})
        for a, b in zip(results["baseline"]["episodes"], results["intent_net_5step"]["episodes"]):
            episodes.append({"training_seed": seed, **{k: a[k] for k in ("environment_seed", "learner_role", "worker_seed")},
                 "baseline": {k: a[k] for k in ("fulfilled_orders", "arrived_orders", "completion_rate", "team_return", "deliveries_by_player")},
                 "intent_net_5step": {k: b[k] for k in ("fulfilled_orders", "arrived_orders", "completion_rate", "team_return", "deliveries_by_player")}})
    summary = {"paired_training_seeds": rows, "initial_policy": read(ROOT / "initial" / f"{split}.json")["summary"], "conditions": {}}
    for c in CONDITIONS:
        summary["conditions"][c] = {}
        for key in ("completion_rate", "mean_deliveries", "mean_team_return", "mean_a_deliveries", "mean_b_deliveries", "mean_both_wait_steps"):
            values = np.array([r[c][key] for r in rows])
            summary["conditions"][c][key] = {"mean": float(values.mean()), "sd_across_training_seeds": float(values.std(ddof=1))}
    summary["mean_difference_pp"] = float(np.mean([r["comparison"]["difference_pp"] for r in rows]))
    save(f"paired_{split}_episodes.json", episodes)
    return summary


def figures(curves, evaluation):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(13, 8.2))
    grid = fig.add_gridspec(2, 3, height_ratios=(1.15, 1), hspace=.43, wspace=.23)
    average = fig.add_subplot(grid[0, :])
    panels = [fig.add_subplot(grid[1, i]) for i in range(3)]
    fig.subplots_adjust(left=.07, right=.97, top=.87, bottom=.13)
    fig.suptitle("Sampled policies: baseline vs five-step IntentNet", x=.07, ha="left", fontsize=18, fontweight="bold", y=.97)
    fig.text(.07, .925, "A, frozen B and workers sample actions | Frozen five-step predictor | Only A manager is trained", color="#475569")
    x = np.array(STEPS)/1000
    values_all = np.array([curves[c] for c in CONDITIONS])
    lower = min(35, 5*np.floor(values_all.min()/5)-5)
    upper = min(100, 5*np.ceil(values_all.max()/5)+5)
    for c in CONDITIONS:
        values = np.array(curves[c])
        mean, sd = values.mean(0), values.std(0, ddof=1)
        average.plot(x, mean, "-o", color=COLORS[c], lw=2.3, label=LABELS[c])
        average.fill_between(x, mean-sd, mean+sd, color=COLORS[c], alpha=.12, linewidth=0)
        average.annotate(f"{mean[-1]:.2f}%", (x[-1], mean[-1]), xytext=(8, 0), textcoords="offset points", color=COLORS[c], va="center")
        for i, axis in enumerate(panels):
            axis.plot(x, values[i], "-o", color=COLORS[c], lw=1.8, markersize=4)
    for axis in [average, *panels]:
        axis.set_xlim(0, 580 if axis is average else 540)
        axis.set_ylim(lower, upper)
        axis.set_xticks(x, ["0", "131", "262", "393", "524"])
        axis.set_xlabel("Additional A-manager steps (thousands)")
        axis.axvline(131.072, color="#94A3B8", linestyle=":")
        axis.grid(axis="y", alpha=.2)
    average.set_ylabel("Order completion (%)")
    average.set_title("Fixed development set: 256 games per checkpoint", loc="left", fontsize=11)
    average.legend(frameon=False, ncol=2, loc="lower right")
    for seed, axis in zip(SEEDS, panels):
        axis.set_title(f"Training seed {seed}", loc="left", fontsize=11)
    panels[0].set_ylabel("Order completion (%)")
    fig.text(.07, .065, "Bands: SD across three training seeds. Each point uses 128 environment seeds x 2 learner roles; these are development, not final evaluation, scores.", fontsize=9, color="#475569")
    fig.text(.07, .035, "Initial manager: 200,000 steps. Final manager: 724,288 steps. Continuous training RNG streams; learning rate reduced after 131,072 additional steps.", fontsize=9, color="#475569")
    fig.savefig(ROOT / "learning_curves.png", dpi=180, facecolor="white")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1, 1.1]})
    fig.subplots_adjust(left=.07, right=.97, top=.8, bottom=.22, wspace=.35)
    fig.suptitle("Final independent evaluation: 512 games per model", x=.07, ha="left", fontsize=16, fontweight="bold", y=.96)
    rows = evaluation["paired_training_seeds"]
    for offset, c in ((-.18, "baseline"), (.18, "intent_net_5step")):
        values = [100*r[c]["completion_rate"] for r in rows]
        bars = axes[0].bar(np.arange(3)+offset, values, width=.34, color=COLORS[c], label=LABELS[c])
        axes[0].bar_label(bars, labels=[f"{v:.2f}" for v in values], fontsize=9, padding=3)
    axes[0].set_xticks(np.arange(3), [str(s) for s in SEEDS])
    axes[0].set(xlabel="Training seed", ylabel="Order completion (%)", ylim=(0, min(100, max(80, 10*np.ceil(max(100*r[c]['completion_rate'] for r in rows for c in CONDITIONS)/10)+10))))
    axes[0].grid(axis="y", alpha=.2)
    axes[0].set_axisbelow(True)
    axes[0].legend(frameon=False, fontsize=9)
    delta = np.array([r["comparison"]["difference_pp"] for r in rows])
    ci = np.array([r["comparison"]["environment_cluster_ci95_pp"] for r in rows])
    axes[1].errorbar(delta, np.arange(3), xerr=np.vstack([delta-ci[:, 0], ci[:, 1]-delta]), fmt="o", color=COLORS["intent_net_5step"], capsize=4)
    axes[1].axvline(0, color="#64748B", linestyle="--")
    axes[1].set_yticks(np.arange(3), [f"Seed {s}" for s in SEEDS])
    axes[1].set(xlabel="IntentNet minus baseline (percentage points)", ylim=(2.5, -.5))
    axes[1].grid(axis="x", alpha=.2)
    fig.text(.07, .09, "Matched 256 environment seeds x 2 learner roles. Intervals: paired 95% bootstrap over environment seeds for each fixed model pair.", fontsize=9, color="#475569")
    fig.text(.07, .045, "Test and final evaluation are separate sets. Final checkpoints were fixed by training budget, not chosen by either evaluation score.", fontsize=9, color="#475569")
    fig.savefig(ROOT / "final_evaluation.png", dpi=180, facecolor="white")
    plt.close(fig)


def table(summary):
    rows = "".join(f"<tr><td>{r['training_seed']}</td><td>{100*r['baseline']['completion_rate']:.2f}%</td><td>{100*r['intent_net_5step']['completion_rate']:.2f}%</td><td>{r['comparison']['difference_pp']:+.2f}</td></tr>" for r in summary["paired_training_seeds"])
    values = summary["conditions"]
    rows += f"<tr><th>Mean</th><th>{100*values['baseline']['completion_rate']['mean']:.2f}%</th><th>{100*values['intent_net_5step']['completion_rate']['mean']:.2f}%</th><th>{summary['mean_difference_pp']:+.2f}</th></tr>"
    return "<table><tr><th>Training seed</th><th>Baseline</th><th>Five-step IntentNet</th><th>Difference (pp)</th></tr>"+rows+"</table>"


def main():
    complete = read(ROOT / "complete.json")
    assert complete["models"] == 6 and complete["source_hashes_unchanged"]
    curves = {c: [[100*report(c, seed, steps, "development")["summary"]["completion_rate"] for steps in STEPS]
                  for seed in SEEDS] for c in CONDITIONS}
    results = {"protocol": read(ROOT / "protocol.json"), "verification": read(ROOT / "checks.json"), "completion": complete,
               "learning_curves": {"additional_a_steps": STEPS, "training_seeds": SEEDS, **curves},
               "test": summarize_split("test"), "evaluation": summarize_split("evaluation"),
               "interpretation": "This comparison measures the effect of a frozen five-step IntentNet with sampled A and B managers and sampled workers throughout training and evaluation. Both arms continue the same original HA2 starting checkpoint. Confidence intervals describe evaluation uncertainty, not training-seed uncertainty."}
    save("results.json", results)
    figures(curves, results["evaluation"])
    page = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Five-step IntentNet comparison</title><style>body{font:16px/1.6 system-ui,sans-serif;color:#152339;max-width:1120px;margin:36px auto;padding:0 22px}img{width:100%}table{border-collapse:collapse;width:100%;margin:20px 0}td,th{padding:10px;text-align:right;border-bottom:1px solid #dbe2ea}th{background:#edf2f7}a{color:#1764ac}.note{color:#475569}</style>
<h1>All-sampled frozen-partner comparison</h1><p>Two conditions only: original HA2 baseline and HA2 with a frozen five-step IntentNet. Three paired training seeds; each learner receives 524,288 additional manager transitions. A, frozen B and both workers sample actions throughout training, development validation, test and final evaluation. B, both workers and IntentNet stay frozen. All models start from the same 200,000-step manager and use the original environment, reward, and masks. This rerun changes the inference modes of B during training and A/B during evaluation; its seed streams and other settings match the prior experiment.</p>
<p class="note">The predictor is the teammate-designated human-trained seed-0 model from checkpoints/intentNet/intent.pt (SHA-256 808e04916d9ea919a606dc3b07ec660863175341d2a681934d7d4c3ee6dc0f13). It outputs 17 task probabilities and five distributions over four directions, conditional on movement. Offsets 0-4 start at the current decision. IntentNet uses item-priority v4 labels and the original 254-value Manager observation. The environment preserves the baseline checkpoint's 225-step order deadlines.</p>
<h2>Development learning curves</h2><p>256 games per checkpoint. Shading shows training-seed SD.</p><img src="learning_curves.png" alt="Development learning curves">
<h2>Endpoint test: 256 games per model</h2>"""+table(results["test"])+"""<h2>Independent final evaluation: 512 games per model</h2>"""+table(results["evaluation"])+"""<img src="final_evaluation.png" alt="Final per-seed completion and paired differences"><p class="note">Completion is fulfilled / arrived orders, including orders still active at the horizon. Means weight the three training seeds equally. Each training run completed 576 games with distinct environment seeds, plus unfinished final games. No checkpoint was selected using the test or final evaluation.</p><p><a href="results.json">Full summary and protocol</a> | <a href="paired_evaluation_episodes.json">Every final matched game</a> | <a href="paired_test_episodes.json">Every matched test game</a> | <a href="seed_manifest.json">Seed manifest</a></p></html>"""
    (ROOT / "report.html").write_text(page, encoding="utf-8")
    print(json.dumps({split: {"initial_completion_pct": 100*results[split]["initial_policy"]["completion_rate"],
                           "conditions": results[split]["conditions"], "mean_difference_pp": results[split]["mean_difference_pp"],
                           "paired_training_seeds": [{"seed": r["training_seed"], "comparison": r["comparison"]} for r in results[split]["paired_training_seeds"]]}
                      for split in ("test", "evaluation")}))


if __name__ == "__main__":
    main()
