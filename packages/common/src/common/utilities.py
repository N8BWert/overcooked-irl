"""
Common utilities for the Overcooked project.
"""

import jax.numpy as jnp
from cogrid.envs.overcooked import v2_objects

# The ingredients in the overcooked game
INGREDIENTS = ["onion", "tomato", "broccoli", "mushroom"]

def make_encode_orders_fn(time_limit: int = 300):
    """
    Create a function that encodes the current orders and their timers into a fixed-size representation.

    Args:
        time_limit: The maximum time limit for orders.
    Returns:
        A function that takes in orders and order timers and returns the encoded representation. 
    """

    ingredient_table = jnp.asarray([[list(r.ingredients).count(i) for i in INGREDIENTS] for r in v2_objects.OPEN_POT_RECIPES], jnp.float32)

    def encode_orders(order_recipes: jnp.ndarray, order_timers: jnp.ndarray) -> jnp.ndarray:
        """
        Encode the current orders and their timers into a fixed-size representation.

        Args:
            order_recipes: A 1D array of order IDs (shape: (n_orders,)).
            order_timers: A 1D array of order timers corresponding to the orders.
        Returns:
            A 1D array of shape (n_orders * 5,) representing the encoded orders.
                The encoding is of the form [num_onions, num_tomatoes, num_broccoli, num_mushrooms, time_remaining] for each order. 
        """
        valid = order_recipes >= 0
        key = jnp.where(valid, order_timers, jnp.iinfo(jnp.int32).max)
        idx = jnp.argsort(key)
        recipe, timer, valid = order_recipes[idx], order_timers[idx], valid[idx]
        counts = jnp.where(valid[:, None], ingredient_table[jnp.maximum(recipe, 0)], 0.0) / 3.0
        time = jnp.where(valid, timer / time_limit, 0.0)[:, None]
        return jnp.concatenate([counts, time], axis=-1).reshape(-1)

    return encode_orders
