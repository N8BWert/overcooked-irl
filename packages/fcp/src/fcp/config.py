"""
The training configuration for training an agent
"""

from dataclasses import dataclass


@dataclass
class TrainingConfig:
    # The name of the base layout to use
    layout: str = "kitchen"
    # The name of the menu to use
    menu: str = "menu1"
    # The time limit for an episode (in steps)
    time_limit: int = 300
    # The maximum number of environments to spin up at once
    num_envs: int = 64
    # The length of a single rollout
    rollout_len: int = 100
    # The number of updates to save in the history
    updates: int = 200
    # The learning rate to use to train
    lr: float = 1e-9
    # The reward discount factor
    gamma: float = 0.99
    # The smoothing factor for GAE
    gae_lambda: float = 0.95
    # The maximum amount of gradient change for PPO
    clip_eps: float = 0.2
    # The coefficient to weight the value function by
    vf_coef: float = 0.5
    # The coefficient to weight the entropy value by
    ent_coef: float = 0.01
    # The maximum norm of the gradient
    max_grad_norm: float = 0.5
    # The number of epochs
    epochs: int = 4
    # The number of minibatches
    minibatches: int = 4
    # The number of runs before making a checkpoint
    checkpoint_every: int = 10
    # The seed for the training
    seed: int = 0
    # The directory to save checkpoints to
    out_dir: str = "self_play_ckpts"

