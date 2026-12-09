"""
An FCP (or PPO self-play) agent for Overcooked.
"""

import flax.serialization
import jax
import jax.numpy as jnp
import numpy as np
from common.utilities import make_encode_orders_fn

from fcp.network import FCPActorCritic, ScannedLSTM

NUM_ACTIONS: int = 7
NONE_ACTION: int = NUM_ACTIONS


class FCPAgent:
    def __init__(self, checkpoint_path, order_feature_size=15, time_limit=300):
        self.net = FCPActorCritic(num_actions=NUM_ACTIONS)
        self.encode_orders = make_encode_orders_fn(time_limit=time_limit)

        # Initialize a parameter tree with the same structure as training.
        # The observation has shape (time=1, batch=1, flattened_features).
        dummy_obs = jnp.zeros((1, 1, 5 * 5 * 35), dtype=jnp.float32)
        dummy_orders = jnp.zeros(
            (1, 1, order_feature_size), dtype=jnp.float32
        )

        dummy_carry = ScannedLSTM.initial_carry(1)

        template = self.net.init(
            jax.random.key(0),
            dummy_carry,
            dummy_obs,
            dummy_orders,
            jnp.full((1, 1), NONE_ACTION, dtype=jnp.int32),
            jnp.zeros((1, 1), dtype=jnp.float32),
            jnp.ones((1, 1), dtype=jnp.bool),
        )

        # Your training script saves params directly using flax.serialization.
        with open(checkpoint_path, "rb") as f:
            self.params = flax.serialization.from_bytes(
                template, f.read()
            )

        self.reset()

        # Compile the single-step inference function.
        self._apply = jax.jit(self._apply_step)

    def reset(self):
        """Reset recurrent state at the beginning of an episode."""
        self.lstm = ScannedLSTM.initial_carry(1)
        self.prev_action = NONE_ACTION
        self.prev_reward = 0.0
        self.reset_hidden = True

    def _apply_step(self, obs, orders, prev_action, prev_reward,
                    reset_hidden, lstm):
        return self.net.apply(
            self.params,
            lstm,
            obs[None, None, :],
            orders[None, None, :],
            prev_action.reshape(1, 1),
            prev_reward.reshape(1, 1),
            reset_hidden.reshape(1, 1),
        )

    def act(self, observation, order_recipe, order_timer, reward=0.0,
            deterministic=True):
        """
        Choose an action from the trained policy.

        observation: Player's flattened observation, shape (875,)
        order_recipe/order_timer: Current order queue arrays
        reward: Reward received by this agent on the previous step
        """

        obs = jnp.asarray(observation, dtype=jnp.float32).reshape(-1)

        # Use the exact same order encoder as training.
        orders = self.encode_orders(
            jnp.asarray(order_recipe),
            jnp.asarray(order_timer),
        )

        self.lstm, logits, _ = self._apply(
            obs,
            orders,
            jnp.asarray(self.prev_action, dtype=jnp.int32),
            jnp.asarray(self.prev_reward, dtype=jnp.float32),
            jnp.asarray(self.reset_hidden),
            self.lstm,
        )

        logits = logits[0, 0]

        if deterministic:
            action = jnp.argmax(logits)
        else:
            action = jax.random.categorical(
                jax.random.key(np.random.randint(0, 2**31)),
                logits,
            )

        action = int(action)

        self.prev_action = action
        self.prev_reward = float(reward)
        self.reset_hidden = False

        return action