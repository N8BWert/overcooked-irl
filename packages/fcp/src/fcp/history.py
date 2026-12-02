"""
The history of training an agent.  A list of history entries can
be parsed to select the checkpoints for FCP training.
"""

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
    # The path to the checkpoint file
    path: str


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
