"""Partner-intent network for the HA2 manager."""

import numpy as np
import torch
from torch import nn

TASKS = (
    "get_onion",
    "get_tomato",
    "get_broccoli",
    "get_mushroom",
    "get_plate",
    "fill_pot_0",
    "fill_pot_1",
    "fill_pot_2",
    "fill_pot_3",
    "get_soup_pot_0",
    "get_soup_pot_1",
    "get_soup_pot_2",
    "get_soup_pot_3",
    "deliver",
    "put_on_counter",
    "get_from_counter",
    "wait",
)
MOVES = ("up", "down", "left", "right")
HORIZON = 1
OBSERVATION = 254
OBSERVATION_VERSION = "manager-v3-original-counter-targets-254"
FEEDS = ("task", "motion", "both")
TRUNKS = {"ha2": (128, 128), "small": (64, 64)}


def suffix_width(feed):
    task = len(TASKS)
    motion = HORIZON * len(MOVES)
    if feed == "task":
        return task
    if feed == "motion":
        return motion
    if feed == "both":
        return task + motion
    raise ValueError(f"feed must be one of {FEEDS}")


class IntentNet(nn.Module):
    def __init__(self, trunk="ha2", shared=True, observation=OBSERVATION, horizon=HORIZON):
        super().__init__()
        if trunk not in TRUNKS:
            raise ValueError(f"trunk must be one of {tuple(TRUNKS)}")
        widths = TRUNKS[trunk]
        self.shared = shared
        self.horizon = horizon
        self.trunk = _mlp(observation, widths) if shared else None
        self.task_trunk = None if shared else _mlp(observation, widths)
        self.motion_trunk = None if shared else _mlp(observation, widths)
        feature = widths[-1]
        self.task_head = nn.Linear(feature, len(TASKS))
        self.motion_head = nn.Linear(feature, horizon * len(MOVES))

    def forward(self, observation):
        if self.shared:
            task_feature = motion_feature = self.trunk(observation)
        else:
            task_feature = self.task_trunk(observation)
            motion_feature = self.motion_trunk(observation)
        task = self.task_head(task_feature)
        motion = self.motion_head(motion_feature).reshape(
            *observation.shape[:-1], self.horizon, len(MOVES)
        )
        return task, motion

    def manager_suffix(self, observation, feed):
        task, motion = self.forward(observation)
        task_p = torch.softmax(task, dim=-1)
        motion_p = torch.softmax(motion, dim=-1).reshape(*motion.shape[:-2], -1)
        if feed == "task":
            suffix = task_p
        elif feed == "motion":
            suffix = motion_p
        elif feed == "both":
            suffix = torch.cat((task_p, motion_p), dim=-1)
        else:
            raise ValueError(f"feed must be one of {FEEDS}")
        return suffix.detach().cpu().numpy().astype(np.float32)


def _mlp(observation, widths):
    layers = []
    last = observation
    for width in widths:
        layers += [nn.Linear(last, width), nn.ReLU()]
        last = width
    return nn.Sequential(*layers)
