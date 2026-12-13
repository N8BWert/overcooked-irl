"""
The network module for the FCP package.

The basics of this network is a convolutional encoder that transforms the (5,5,35) observations into
a flattened vector of size 800, which is concatenated, by the order queue, the previous action, and
the previous reward.  This is fed into an MPL, into an LSTM, and finally into a separate policy
and value head so we can use this network for actor-critic training.  This should be pretty much
the same as the FCP network used in the original paper substituting the ResNet encoder for a 
convolutional encoder.
"""

import functools
from abc import abstractmethod

import flax.linen as nn
import jax
import jax.numpy as jnp


class ResidualBlock(nn.Module):
    """
    A residual block for the convolutional encoder. 
    """
    channels: int

    @nn.compact
    def __call__(self, x):
        h = nn.relu(x)
        h = nn.Conv(self.channels, (3, 3), padding="SAME")(h)
        h = nn.relu(h)
        h = nn.Conv(self.channels, (3, 3), padding="SAME")(h)
        return x + h


class ConvEncoder(nn.Module):
    """
    3 sections of a conv3x3 -> 2 residual blocks with (16, 32, 32) channels.
    """

    channels: tuple[int, int, int] = (16, 32, 32)
    blocks_per_section: int = 2

    @nn.compact
    def __call__(self, x):
        for c in self.channels:
            x = nn.Conv(c, (3, 3), padding="SAME")(x)
            for _ in range(self.blocks_per_section):
                x = ResidualBlock(channels=c)(x)
        x = nn.relu(x)
        return x.reshape(x.shape[0], -1)


class ScannedLSTM(nn.Module):
    """
    A scanned LSTM that can be used with jax.vmap to process a batch of sequences.
    """

    features: int = 256

    @functools.partial(
        nn.scan,
        variable_broadcast="params",
        split_rngs={"params": False},
        in_axes=0,
        out_axes=0,
    )
    @nn.compact
    def __call__(self, carry, inputs):
        x, reset = inputs
        c, h = carry
        keep = (~reset)[:, None]
        carry = (jnp.where(keep, c, 0.0), jnp.where(keep, h, 0.0))
        carry, y = nn.OptimizedLSTMCell(self.features)(carry, x)
        return carry, y

    @staticmethod
    def initial_carry(batch_size: int, features: int = 256):
        z = jnp.zeros((batch_size, features), jnp.float32)
        return (z, z)


class FCPNetwork(nn.Module):
    @abstractmethod
    def forward_pass(self, carry, obs, object_distances, encoded_orders, prev_action, prev_reward, reset):
        ...


class FCPActorCritic(FCPNetwork):
    """
    The actor critic network that will be trained using FCP 
    """

    num_actions: int = 7
    view_shape: tuple[int, int, int] = (5, 5, 35)
    hidden: int = 512
    object_distances_dim: int = 14

    def forward_pass(self, carry, obs, object_distances, encoded_orders, prev_action, prev_reward, reset):
        """
        Call the network with the given inputs.

        Args:
            carry: The LSTM carry state.
            obs: The observation tensor of shape (time, batch, height, width, channels).
            object_distances: The object distances tensor of shape (time, batch, features).
            encoded_orders: The encoded orders tensor of shape (time, batch, features).
            prev_action: The previous action tensor of shape (time, batch).
            prev_reward: The previous reward tensor of shape (time, batch).
            reset: A boolean tensor indicating whether to reset the LSTM state. 
        """
        T, B = obs.shape[:2]
        view = obs.reshape(T * B, *self.view_shape).astype(jnp.float32)
        if encoded_orders is None:
            extra = jnp.zeros((T * B, 0), jnp.float32)
        else:
            extra = encoded_orders.reshape(T * B, -1).astype(jnp.float32)

        if object_distances is None:
            object_distances = jnp.zeros((T * B, self.object_distances_dim), jnp.float32)
        else:
            object_distances = object_distances.reshape(T * B, -1).astype(jnp.float32)

        z = ConvEncoder()(view)
        a1h = jax.nn.one_hot(prev_action.reshape(-1), self.num_actions + 1)
        r = prev_reward.reshape(-1, 1).astype(jnp.float32)
        z = jnp.concatenate([z, object_distances, extra, a1h, r], axis=-1)
        z = nn.relu(nn.Dense(self.hidden)(z))
        z = z.reshape(T, B, -1)

        carry, y = ScannedLSTM(self.hidden)(carry, (z, reset))
        pi = nn.relu(nn.Dense(self.hidden)(y))
        logits = nn.Dense(self.num_actions, kernel_init=nn.initializers.orthogonal(0.01))(pi)
        v = nn.relu(nn.Dense(self.hidden)(y))
        value = nn.Dense(1, kernel_init=nn.initializers.orthogonal(1.0))(v)[..., 0]
        return carry, logits, value

    @nn.compact
    def __call__(self, carry, obs, object_distances, encoded_orders, prev_action, prev_reward, reset):
        return self.forward_pass(carry, obs, object_distances, encoded_orders, prev_action, prev_reward, reset)
