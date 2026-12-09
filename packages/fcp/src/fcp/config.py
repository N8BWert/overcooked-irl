"""
The training configuration for training an agent
"""

from dataclasses import dataclass


@dataclass
class TrainingConfig:
    # The maximum number of environments to spin up at once
    num_envs: int = 96
    # The length of a single rollout
    rollout_len: int = 256
    # The number of updates to save in the history
    updates: int = 200
    # The learning rate to use to train
    lr: float = 1e-4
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
    epochs: int = 6
    # The number of minibatches
    minibatches: int = 4
    # The number of runs before making a checkpoint
    checkpoint_every: int = 10
    # The seed for the training
    seed: int = 0
    # The directory to save checkpoints to
    out_dir: str = "self_play_ckpts"
    # The stage 1 reward threshold for moving to stage 2
    stage_1_threshold: float = 150.0
    # The maximum number of updates to run for stage 1
    stage_1_max_updates: int = 2000
    # The stage 2 reward threshold for moving to stage 3
    stage_2_threshold: float = 150.0
    # The maximum number of updates to run for stage 2
    stage_2_max_updates: int = 2000
    # The stage 3 reward threshold for moving to stage 4
    stage_3_threshold: float = 150.0
    # The maximum number of updates to run for stage 3
    stage_3_max_updates: int = 2000
    # The stage 4 reward threshold for moving to stage 5
    stage_4_threshold: float = 150.0
    # The maximum number of updates to run for stage 4
    stage_4_max_updates: int = 2000

