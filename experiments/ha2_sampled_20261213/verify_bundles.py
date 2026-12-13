"""Verify published hashes and sampled native coplay/replay for all six endpoints."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    repo, output = args.repo.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    sys.path[:0] = [str(p) for p in repo.glob("packages/*/src")]
    os.chdir(repo)
    import torch
    from ha2.recording import CoplaySession, replay_records

    torch.set_num_threads(1)
    root = repo / "checkpoints/ha2-sampled-comparison"
    manifest = json.loads((root / "manifest.json").read_text())
    protocol = json.loads((repo / "experiments/ha2_sampled_20261213/protocol.json").read_text())
    verified_files = 0
    for entry in manifest["bundles"]:
        bundle = (repo / entry["path"]).resolve()
        assert bundle.is_relative_to(repo)
        for name, expected in entry["files"].items():
            path = (bundle / name).resolve()
            assert path.is_relative_to(bundle)
            assert digest(path) == expected["sha256"] and path.stat().st_size == expected["bytes"]
            verified_files += 1
        config = json.loads((bundle / "config.json").read_text())
        assert config["manager_inference"] == config["worker_inference"] == "sampled"
        assert digest(bundle / "worker.zip") == protocol["frozen_worker_sha256"]
    intent_path = repo / "checkpoints/intentNet/intent.pt"
    assert digest(intent_path) == protocol["intent_sha256"]
    results = []
    for condition in ("baseline", "intent_net_5step"):
        for seed in (501, 502, 503):
            bundle = root / condition / f"seed_{seed}"
            session = CoplaySession(bundle, output / "recordings", "automated_validation", 1, 200,
                                    source="automated_smoke_test", include_intent=condition == "intent_net_5step")
            calls = {"manager": 0, "worker": 0}
            def audit_predict(model, label):
                original = model.predict
                def sampled(*values, **kwargs):
                    assert kwargs.get("deterministic") is False, label
                    calls[label] += 1
                    return original(*values, **kwargs)
                model.predict = sampled
            try:
                assert session.manager.num_timesteps == 724288
                assert session.manager.observation_space.shape == ((291,) if condition == "intent_net_5step" else (254,))
                assert all(torch.isfinite(value).all() for value in session.manager.policy.state_dict().values())
                audit_predict(session.manager, "manager")
                audit_predict(session.worker, "worker")
                torch.manual_seed(91213 + seed)
                session.start(91213 + seed)
                for _ in range(16):
                    done, _ = session.step(6, {"source": "automated_smoke_test", "action": "wait"})
                    assert not done
            finally:
                session.close()
            transitions = sum(row["type"] == "transition" for _, row in replay_records(session.path))
            assert transitions == 16 and calls == {"manager": 16, "worker": 16}
            results.append({"condition": condition, "seed": seed, "sampled_calls": calls,
                            "replay_verified_transitions": transitions,
                            "recording": session.path.relative_to(output).as_posix()})
    assert digest(intent_path) == protocol["intent_sha256"]
    report = {"bundles_verified": len(manifest["bundles"]), "files_verified": verified_files,
              "trained_endpoints_tested": 6, "worker_and_intentnet_hashes_unchanged": True,
              "native_coplay_and_replay": results}
    (output / "native_bundle_checks.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
