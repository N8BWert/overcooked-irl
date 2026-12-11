"""
The history of training an agent.  A list of history entries can
be parsed to select the checkpoints for FCP training.
"""

import argparse
import json
from dataclasses import dataclass

import numpy as np
from dataclasses_json import dataclass_json


@dataclass_json
@dataclass
class HistoryEntry:
    # The update number that the history entry was saved at
    update: int
    # The return value from the episode
    episode_return: float
    # The path to the worker checkpoint
    worker_checkpoint: str
    # The path to the manager checkpoint
    manager_checkpoint: str


def parse_history_file(file_path: str) -> list[HistoryEntry]:
    """
    Parse a history file and return a list of HistoryEntry objects.

    Args:
        file_path: The path to the history file.
    Returns:
        A list of HistoryEntry objects.
    """
    with open(file_path, "r") as f:
        data = json.load(f)
    return [HistoryEntry.from_dict(entry) for entry in data]

def select_fcp_checkpoints(
    history: list[HistoryEntry]
) -> tuple[HistoryEntry, HistoryEntry, HistoryEntry]:
    """
    Select the untrained checkpoint, 50% of final score checkpoint, and
    final score checkpoint

    Args:
        history (list[History]): A list of the history entry checkpoints
    Returns:
        (untrained checkpoint, 50% checkpoint, final checkpoint) 
    """
    history.sort(key = lambda k : k.update)
    scored = [h for h in history[1:] if not np.isnan(h.episode_return)]
    final_skill = float(np.mean([h.episode_return for h in scored[-3:]]))
    target = 0.5 * final_skill
    mid = min(scored, key=lambda h: abs(h.episode_return - target))
    return (
        history[0],
        mid,
        history[-1]
    )


def parse_args() -> tuple[str, int, int, int, str]:
    parser = argparse.ArgumentParser(description="Select the FCP checkpoints from our FCP pool to use for training.")
    parser.add_argument("--base-dir", type=str, help="The base directory to search for checkpoints", default="ha2/fcp/pool")
    parser.add_argument("-n", type=int, help="The number of different seeds to select checkpoints from", default=35)
    parser.add_argument("--checkpoint-every", type=int, help="The number of updates between checkpoints", default=20000)
    parser.add_argument("--total-updates", type=int, help="The total number of updates to train for", default=400000)
    parser.add_argument("-o", "--output", type=str, help="The output file to save the checkpoints to train on with", default="fcp_training_checkpoints.json")
    args = parser.parse_args()
    return args.base_dir, int(args.n), int(args.checkpoint_every), int(args.total_updates), args.output

def main():
    base_dir, n, checkpoint_every, total_updates, output = parse_args()
    fcp_training_checkpoints: list[HistoryEntry] = []
    for i in range(1, n + 1):
        print(f"Selecting checkpoints for seed {i}...")
        history_entries: list[HistoryEntry] = []

        # Load the history file from the initial network
        with open(f"{base_dir}/{i}/initial/evaluation_{i * 3 + 2}.json", "r") as f:
            data = json.load(f)
            history_entries.append(HistoryEntry(
                update=0,
                episode_return=data[0]["team_return"],
                worker_checkpoint=f"{base_dir}/{i}/worker.zip",
                manager_checkpoint=f"{base_dir}/{i}/initial/manager.zip"
            ))

        # Load the history file for each of the checkpoints
        snapshot_path = f"{base_dir}/{i}/snapshots"
        for checkpoint in range(checkpoint_every, total_updates + 1, checkpoint_every):
            with open(f"{snapshot_path}/{checkpoint}/evaluation_{i * 3 + 2}.json", "r") as f:
                data = json.load(f)
                history_entries.append(HistoryEntry(
                    update=checkpoint,
                    episode_return=data[0]["team_return"],
                    worker_checkpoint=f"{base_dir}/{i}/worker.zip",
                    manager_checkpoint=f"{snapshot_path}/{checkpoint}/manager.zip"
                ))

        untrained, mid, final = select_fcp_checkpoints(history_entries)
        fcp_training_checkpoints.extend([untrained, mid, final])
    
    # Save the selected checkpoints to a file
    print(f"Saving selected checkpoints to {output}...")
    with open(output, "w") as f:
        json.dump([entry.to_dict() for entry in fcp_training_checkpoints], f, indent=4)
    print("Done!")

if __name__ == "__main__":
    main()
