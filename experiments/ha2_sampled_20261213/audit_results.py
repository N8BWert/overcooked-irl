"""Verify saved budgets, policy modes, paired seeds, and independently summed scores."""

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import zipfile


CONDITIONS = ("baseline", "intent_net_5step")
SEEDS = (501, 502, 503)
STEPS = (131072, 262144, 393216, 524288)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def audit(root):
    protocol, complete = read(root / "protocol.json"), read(root / "complete.json")
    results, manifest = read(root / "results.json"), read(root / "seed_manifest.json")
    assert complete["models"] == 6 and complete["total_formal_training_steps"] == 3145728
    assert complete["source_hashes_unchanged"] and complete["all_frozen_checks_passed"]
    assert all(value == "sampled" for value in protocol["inference"].values())
    assert protocol["default_bundle_seed"] == 501
    for name, key in (("run_experiment.py", "runner_sha256"), ("analyze.py", "analysis_sha256"),
                      ("seed_manifest.json", "seed_manifest_sha256"), ("source_provenance.json", "source_provenance_sha256")):
        assert digest(root / name) == protocol[key], name
    provenance = read(root / "source_provenance.json")
    for name, expected in provenance["source_sha256"].items():
        assert digest(root / name.replace("\\", "/")) == expected, name

    model_rows, verified_reports, verified_games = [], 0, 0
    def check_report(path, model, split):
        nonlocal verified_reports, verified_games
        report = read(path)
        assert report["manager_sha256"] == digest(model), str(path)
        assert report["inference"] == protocol["inference"]
        assert report["frozen_parameters_verified"]
        rows = report["episodes"]
        cases = [[r[k] for k in ("environment_seed", "learner_role", "worker_seed")] for r in rows]
        assert cases == manifest["evaluation"][split], str(path)
        for row in rows:
            assert row["episode_steps"] == 900
            assert row["arrived_orders"] == row["fulfilled_orders"] + row["expired_orders"] + row["active_orders"]
            assert sum(row["deliveries_by_player"]) == row["fulfilled_orders"]
            assert sum(row["deliveries_by_recipe"].values()) == row["fulfilled_orders"]
            for order in row["orders"].values():
                assert order["arrived"] == order["fulfilled"] + order["expired"] + order["active"]
        arrived = sum(r["arrived_orders"] for r in rows)
        fulfilled = sum(r["fulfilled_orders"] for r in rows)
        mean_return = statistics.mean(r["team_return"] for r in rows)
        assert report["summary"]["games"] == len(rows)
        assert report["summary"]["arrived_orders"] == arrived
        assert report["summary"]["fulfilled_orders"] == fulfilled
        assert abs(report["summary"]["completion_rate"] - fulfilled / arrived) < 1e-12
        assert abs(report["summary"]["mean_team_return"] - mean_return) < 1e-12
        verified_reports += 1
        verified_games += len(rows)
        return report["summary"]

    for split in ("development", "test", "evaluation"):
        check_report(root / "initial" / f"{split}.json", root / "initial/baseline.zip", split)
    endpoints = {split: {c: [] for c in CONDITIONS} for split in ("test", "evaluation")}
    for condition in CONDITIONS:
        for seed in SEEDS:
            folder = root / condition / f"seed_{seed}"
            training = read(folder / "training_complete.json")
            endpoint = folder / "step_524288/manager.zip"
            assert training["additional_a_steps"] == 524288
            assert training["cumulative_a_steps"] == 724288
            assert training["completed_games"] == training["distinct_environment_seeds"] == 576
            assert training["frozen_parameters_verified"] and training["final_sha256"] == digest(endpoint)
            rows = [json.loads(line) for line in (folder / "training_episodes.jsonl").read_text().splitlines()]
            assert len(rows) == len({r["environment_seed"] for r in rows}) == 576
            expected_seeds = {s for stream in manifest["training"][str(seed)] for s in stream["environment_seeds"][:36]}
            assert {r["environment_seed"] for r in rows} == expected_seeds
            for steps in STEPS:
                checkpoint = folder / f"step_{steps:06d}"
                config = read(checkpoint / "config.json")
                assert config["cumulative_a_steps"] == 200000 + steps
                assert config["manager_inference"] == config["partner_manager_inference"] == config["worker_inference"] == "sampled"
                with zipfile.ZipFile(checkpoint / "manager.zip") as bundle:
                    model_data = json.loads(bundle.read("data"))
                assert model_data["num_timesteps"] == 200000 + steps
                check_report(checkpoint / "development.json", checkpoint / "manager.zip", "development")
            for split in ("test", "evaluation"):
                summary = check_report(endpoint.parent / f"{split}.json", endpoint, split)
                endpoints[split][condition].append(summary)
            model_rows.append({"condition": condition, "training_seed": seed,
                               "checkpoint": endpoint.relative_to(root).as_posix(),
                               "manager_sha256": digest(endpoint), "cumulative_steps": 724288,
                               "completed_training_games": 576, "frozen_parameters_verified": True})
    summaries = {}
    for split in ("test", "evaluation"):
        means = {c: 100 * statistics.mean(row["completion_rate"] for row in endpoints[split][c]) for c in CONDITIONS}
        difference = means["intent_net_5step"] - means["baseline"]
        assert abs(results[split]["mean_difference_pp"] - difference) < 1e-10
        for condition in CONDITIONS:
            assert abs(100 * results[split]["conditions"][condition]["completion_rate"]["mean"] - means[condition]) < 1e-10
        summaries[split] = {"baseline_mean_pct": means["baseline"], "intent_mean_pct": means["intent_net_5step"],
                            "mean_difference_pp": difference,
                            "per_seed_difference_pp": [100 * (b["completion_rate"] - a["completion_rate"])
                                                       for a, b in zip(endpoints[split]["baseline"], endpoints[split]["intent_net_5step"])]}
    audit_result = {"trained_models_verified": 6, "models": model_rows, "reports_verified": verified_reports,
                    "evaluation_games_verified": verified_games, "inference": protocol["inference"],
                    "frozen_source_hashes_verified": True, "budgets_and_seed_streams_verified": True,
                    "order_accounting_verified": True, "default_bundle_seed": 501, **summaries}
    save(root / "endpoint_audit.json", audit_result)
    save(root / "report_summary.json", {"inference": "sampled throughout", **summaries,
         "scope": "Three paired training seeds; original fixed starting checkpoint and frozen partner; 225-step deadlines and 900-step episodes.",
         "worker_and_intentnet_retrained": False, "models": 6,
         "confidence_interval_scope": "Paired environment-seed uncertainty for fixed trained model pairs; see results.json for intervals."})
    print(json.dumps({k: v for k, v in audit_result.items() if k != "models"}, indent=2))
    return audit_result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    audit(parser.parse_args().root.resolve())
