"""
Common utilities for the Overcooked project.
"""

import json
import os

import cogrid.core.pipeline.interactions as interactions
import jax.numpy as jnp
from cogrid.backend import xp
from cogrid.backend.array_ops import set_at
from cogrid.envs.overcooked import v2_objects

# The directory where the layout files are stored.
LAYOUT_DIR = os.path.join(os.path.dirname(__file__), "../../../../assets/layouts")
ASSETS_DIR = os.path.join(os.path.dirname(__file__), "../../../../assets")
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

def read_layout_file(layout_name: str) -> list[str]:
    """
    Read a layout file and return its content.

    Args:
        layout_name: The name of the layout file (without extension).
    Returns:
        The contents of the layout file as a list of strings, where each string is a line in the file.
    """
    contents: list[str] = []
    with open(os.path.join(ASSETS_DIR, "layouts", f"{layout_name}.txt"), "r") as f:
        for line in f.readlines():
            contents.append(line.strip())
    return contents

def read_menu_file(menu_name: str) -> dict[str, float]:
    """
    Read a menu file and return its contents as a dictionary.

    Args:
        menu_name: The name of the menu file (without extension).
    Returns:
        A dictionary mapping recipe names to their spawn probabilities. 
    """
    with open(os.path.join(ASSETS_DIR, "menus", f"{menu_name}.json"), "r") as f:
        return json.load(f)

cogrid_deliver = interactions.branch_place_on_consume

def least_time(item):
    """
    Deliver a soup matching order with the least time left instead of the leftmost one.
    """
    delivered, changes = cogrid_deliver(item)
    orders = item.extra.get("order_recipe")
    timers = item.order_timer
    is_active = xp.where(orders >= 0, True, False)
    same_soup = item.recipe_result[xp.maximum(orders, 0)] == item.held_item
    matching = is_active & same_soup
    can_consume = delivered & xp.any(matching)
    time_left = xp.where(matching, timers, 100000)
    choose = xp.argmin(time_left)
    changes["order_recipe"] = xp.where(can_consume, set_at(orders, choose, -1), orders)
    changes["order_timer"] = xp.where(can_consume, set_at(timers, choose, 0), timers)
    return delivered, changes

