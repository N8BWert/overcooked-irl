"""Prepare a fresh, pinned copy of the all-sampled comparison without training."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import zipfile


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    source = root / "source"
    source.mkdir()
    provenance = json.loads((HERE / "source_provenance.json").read_text(encoding="utf-8"))
    inputs = (
        (provenance["environment_source_commit"],
         ["packages/ha2", "packages/common", "packages/layouts", "assets", "checkpoints/ha2-menu20"]),
        (provenance["intent_source_commit"], ["packages/intent_predictor", "checkpoints/intentNet"]),
    )
    for index, (commit, paths) in enumerate(inputs):
        archive = root / f"source_{index}.zip"
        subprocess.run(["git", "-C", str(REPO), "archive", "--format=zip", f"--output={archive}", commit, *paths], check=True)
        with zipfile.ZipFile(archive) as bundle:
            for item in bundle.infolist():
                if not (source / item.filename).resolve().is_relative_to(source):
                    raise ValueError("Archive entry escapes the pinned source directory.")
            bundle.extractall(source)
    for relative, expected in provenance["source_sha256"].items():
        path = root / relative.replace("\\", "/")
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Pinned source hash differs: {relative}")
    for name in ("run_experiment.py", "analyze.py", "source_provenance.json"):
        shutil.copyfile(HERE / name, root / name)
    print(json.dumps({"prepared": str(root), "next": ["run_experiment.py check", "run_experiment.py run"]}))


if __name__ == "__main__":
    main()
