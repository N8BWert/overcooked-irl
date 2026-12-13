"""Package audited sampled endpoints and reports into the repository checkout."""

import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

from audit_results import audit, read, save


CONDITIONS = ("baseline", "intent_net_5step")
SEEDS = (501, 502, 503)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def publish(root, repo):
    verification = audit(root)
    protocol = read(root / "protocol.json")
    assert verification["default_bundle_seed"] == 501
    source = root / "source/checkpoints/ha2-menu20"
    worker = source / "worker.zip"
    original_config = read(source / "config.json")
    frozen_sha = digest(source / "manager.zip")
    assert digest(worker) == protocol["frozen_worker_sha256"]
    assert digest(repo / "checkpoints/intentNet/intent.pt") == protocol["intent_sha256"]
    published = repo / "checkpoints/ha2-sampled-comparison"
    experiment = repo / "experiments/ha2_sampled_20261213"
    experiment.mkdir(parents=True, exist_ok=True)
    entries = []

    def bundle(destination, model, condition, seed, reports, additional_steps):
        destination.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(model, destination / "manager.zip")
        shutil.copyfile(worker, destination / "worker.zip")
        config = copy.deepcopy(original_config)
        config.update(manager_inference="sampled", worker_inference="sampled", shared_parameters=not bool(additional_steps),
                      fcp=False, fcp_pool=None, parallel_games=16 if additional_steps else original_config["parallel_games"], training_seed=seed,
                      training_mode="frozen_partner_ppo" if additional_steps else "historical_self_play_initialization",
                      partner_manager_inference="sampled", additional_manager_steps=additional_steps,
                      cumulative_manager_steps=200000 + additional_steps,
                      initial_manager_sha256=frozen_sha, frozen_partner_manager_sha256=frozen_sha,
                      frozen_partner_checkpoint="checkpoints/ha2-sampled-comparison/frozen-partner",
                      experiment="experiments/ha2_sampled_20261213", condition=condition,
                      initial_environment_revision=original_config.get("environment_revision"),
                      environment_revision=read(root / "source_provenance.json")["environment_source_commit"] if additional_steps else original_config.get("environment_revision"),
                      runtime_environment_source_commit=read(root / "source_provenance.json")["environment_source_commit"],
                      training_environment_source_commit=read(root / "source_provenance.json")["environment_source_commit"] if additional_steps else original_config.get("environment_revision"),
                      training_reward_definition="Original pinned environment: delivery reward and expiry penalty, plus the original Manager potential shaping during PPO.",
                      checkpoint_selection="fixed_training_endpoint" if additional_steps else "fixed_initial_checkpoint",
                      worker_sha256=digest(worker), manager_sha256=digest(model))
        if condition == "intent_net_5step":
            config.update(observation="manager features plus frozen five-step partner intent probabilities",
                          intent_source="intent", intent_feed="both", intent_baseline=None,
                          intent_path="checkpoints/intentNet/intent.pt", intent_sha256=protocol["intent_sha256"])
        save(destination / "config.json", config)
        hashes = {name: digest(destination / name) for name in ("worker.zip", "manager.zip", "config.json")}
        save(destination / "validation.json", {
            "layout": config["layout"], "menu": config["menu"], "horizon": 900, "order_time_limit": 225,
            "manager_inference": "sampled", "worker_inference": "sampled", "partner_manager_inference": "sampled",
            "evaluation_scope": "One learner paired with the fixed original Manager and Worker; both roles evaluated.",
            "partner_manager_sha256": frozen_sha, "condition": condition, "training_seed": seed,
            "additional_manager_steps": additional_steps, "cumulative_manager_steps": 200000 + additional_steps,
            "worker_and_intentnet_retrained": False, "checkpoint_sha256": hashes,
            "development": reports["development"]["summary"], "test": reports["test"]["summary"],
            "heldout": reports["evaluation"]["summary"],
            "evaluation_report": "experiments/ha2_sampled_20261213/results.json",
            "limitations": ["One fixed starting checkpoint, partner and environment.",
                            "Fixed training budget; no convergence claim.",
                            "The default seed was fixed before results; no test-based model selection.",
                            "These frozen-partner scores are not learned-policy self-play or human-coplay scores."]})
        save(destination / "training_provenance.json", {
            "source_run": "intent_five_step_sampled_20261213", "source_checkpoint_sha256": digest(model),
            "training_seed": seed, "additional_manager_steps": additional_steps,
            "cumulative_manager_steps": 200000 + additional_steps, "frozen_partner_manager_sha256": frozen_sha,
            "frozen_worker_sha256": digest(worker), "frozen_intent_sha256": protocol["intent_sha256"],
            "protocol_sha256": digest(root / "protocol.json")})
        entries.append({"path": destination.relative_to(repo).as_posix(), "condition": condition,
                        "training_seed": seed, "files": {p.name: {"sha256": digest(p), "bytes": p.stat().st_size}
                                                              for p in sorted(destination.iterdir()) if p.is_file()}})

    for condition in CONDITIONS:
        for seed in SEEDS:
            endpoint = root / condition / f"seed_{seed}/step_524288"
            reports = {split: read(endpoint / f"{split}.json") for split in ("development", "test", "evaluation")}
            bundle(published / condition / f"seed_{seed}", endpoint / "manager.zip", condition, seed, reports, 524288)
    bundle(published / "frozen-partner", source / "manager.zip", "frozen_partner", 88,
           {split: read(root / "initial" / f"{split}.json") for split in ("development", "test", "evaluation")}, 0)

    backup = root / "previous_default_bundles"
    backup.mkdir(exist_ok=True)
    for name, condition in (("ha2-menu20", "baseline"), ("ha2-intent-both", "intent_net_5step")):
        destination = repo / "checkpoints" / name
        if not (backup / name).exists():
            shutil.copytree(destination, backup / name)
        # Remove only tracked files belonging to the old bundle after backing it up.
        tracked = subprocess.check_output(["git", "-C", str(repo), "ls-files", f"checkpoints/{name}"], text=True).splitlines()
        retained = {"manager.zip", "worker.zip", "config.json", "validation.json", "training_provenance.json"}
        for relative in tracked:
            path = (repo / relative).resolve()
            assert path.is_relative_to(destination.resolve()), relative
            if path.relative_to(destination.resolve()).as_posix() not in retained:
                path.unlink(missing_ok=True)
        endpoint = root / condition / "seed_501/step_524288"
        reports = {split: read(endpoint / f"{split}.json") for split in ("development", "test", "evaluation")}
        bundle(destination, endpoint / "manager.zip", condition, 501, reports, 524288)

    result_names = ("run_experiment.py", "analyze.py", "protocol.json", "seed_manifest.json", "source_provenance.json",
                    "runtime_environment.json", "checks.json", "comparison_to_previous.json", "integration_checks.json", "complete.json",
                    "results.json", "report_summary.json", "endpoint_audit.json", "report.html", "learning_curves.png",
                    "final_evaluation.png", "paired_test_episodes.json", "paired_evaluation_episodes.json")
    for name in result_names:
        shutil.copyfile(root / name, experiment / name)
    for name in ("baseline_release_checks.json", "early_release.json", "report_rendering.json"):
        if (root / name).exists():
            shutil.copyfile(root / name, experiment / name)
    for condition in CONDITIONS:
        for seed in SEEDS:
            source_job = root / condition / f"seed_{seed}"
            target_job = experiment / condition / f"seed_{seed}"
            for path in source_job.rglob("*.json"):
                if path.name.endswith(".progress.json") or path.name == "progress.json":
                    continue
                target = target_job / path.relative_to(source_job)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
            shutil.copyfile(source_job / "training_episodes.jsonl", target_job / "training_episodes.jsonl")
    (experiment / "initial").mkdir(exist_ok=True)
    for path in (root / "initial").glob("*.json"):
        if not path.name.endswith(".progress.json"):
            shutil.copyfile(path, experiment / "initial" / path.name)
    save(published / "manifest.json", {"experiment": "experiments/ha2_sampled_20261213", "default_seed": 501,
         "selection": "All six fixed endpoints; defaults preselected before results.", "bundles": entries})
    save(root / "publication.json", {"repository": str(repo), "bundles": entries,
         "intentnet_sha256_unchanged": digest(repo / "checkpoints/intentNet/intent.pt") == protocol["intent_sha256"]})
    print(json.dumps({"published_bundles": len(entries), "trained_endpoints": 6, "default_seed": 501}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    publish(args.root.resolve(), args.repo.resolve())
