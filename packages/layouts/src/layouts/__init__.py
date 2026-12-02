"""
A way to register our custom layouts with the overcooked cogrid registry.
"""

import copy
import functools
import json
import os

import cogrid.core.pipeline.interactions as interactions
from cogrid.backend import xp
from cogrid.backend.array_ops import set_at
from cogrid.core.grid import layouts
from cogrid.core.pipeline.rewards import Reward, _compute_fwd_positions
from cogrid.envs import _make_v2_env, _v2_base_config, _v2_shaping_rewards, registry
from cogrid.envs.overcooked import v2_objects
from cogrid.envs.overcooked.config import (
    build_order_extra_state,
    build_order_hud_fn,
)
from cogrid.envs.overcooked.rewards import ExpiredOrderPenalty

# The directory where the layout files are stored.
LAYOUT_DIR = os.path.join(os.path.dirname(__file__), "../../../../assets/layouts")
ASSETS_DIR = os.path.join(os.path.dirname(__file__), "../../../../assets")

# THe number of ticks for a given order (in ticks)
ORDER_TIME_LIMIT: int = 225 # 225 / 5 = 45 seconds


class OrderDeliveryReward(Reward):
    """
    Added coefficient when a delivery consumes an active order (plus a tip
    for leftover time); -coefficient when a soup is delivered that matches no
    order.

    This is the same as OrderDeliveryReward, but recognises V2's open_delivery_zone
    ('X'). 
    """

    def __init__(
        self,
        *,
        order_time_limit: int = ORDER_TIME_LIMIT,
        tip_coefficient: float = 0.0,
        penalize_incorrect: bool = True,
        **kw
    ):
        super().__init__(**kw)
        self.order_time_limit = order_time_limit
        self.tip_coefficient = tip_coefficient
        self.penalize_incorrect = penalize_incorrect

    def compute(
        self,
        prev_state: dict,
        state: dict,
        actions: dict,
        reward_config: dict,
    ):
        type_ids, n_agents = reward_config["type_ids"], reward_config["n_agents"]
        coef = self.get_coefficient(state)

        # Did an agent drop a soup on a delivery zone this step?
        _, _, _, in_bounds, fwd_types = _compute_fwd_positions(prev_state)
        is_interact = actions == reward_config["action_pickup_drop_idx"]
        held = prev_state.agent_inv[:, 0]
        held_col = xp.where(held == -1, xp.int32(0), held  + 1)
        accepts = reward_config["static_tables"]["PLACE_ON_GUARD"][fwd_types, held_col] == 1
        faces_dz = (fwd_types == type_ids["delivery_zone"]) | (fwd_types == type_ids["open_delivery_zone"])
        any_delivery = xp.any(is_interact & (held != -1) & accepts & faces_dz & in_bounds)

        # Did a delivery consume an order slot
        consumed = (prev_state.order_recipe >= 0) & (state.order_recipe == -1)
        any_consumed = xp.any(consumed) & any_delivery

        total = xp.where(any_consumed, coef, xp.float32(0.0))
        if self.tip_coefficient:
            remaining = prev_state.order_timer[xp.argmax(consumed)].astype(xp.float32)
            total = total + xp.where(any_consumed, remaining / self.order_time_limit * self.tip_coefficient, xp.float32(0.0))
        if self.penalize_incorrect:
            total = total - xp.where(any_delivery & ~any_consumed, coef, xp.float32(0.0))
        return xp.full(n_agents, total, dtype=xp.float32)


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

def build_order_tick(order_config, recipe_results):
    """Factory that returns an order-queue tick function.

    Pre-computes spawn probabilities and time limit from *order_config*
    and closes over them so the returned ``tick`` never reads from
    ``static_tables``.

    As a note I copied this from the cogrid environment code and changed it
    so that a new order will spawn whenever there are no orders

    Parameters
    ----------
    order_config : dict or None
        If None, returns a no-op tick. Otherwise must contain
        ``spawn_probs`` (dict mapping result name to probability),
        ``max_active`` (default 3), ``time_limit`` (default 200).
    recipe_results : list[str]
        Ordered list of recipe result names (e.g. ``["onion_soup", "tomato_soup"]``)
        matching the recipe index ordering from ``Pot.recipes``.

    Returns:
    -------
    callable
        ``tick(state, scope_config) -> EnvState``
    """
    import numpy as _np

    if order_config is None:

        def noop_tick(state, scope_config):
            return state

        return noop_tick

    time_limit = _np.int32(order_config.get("time_limit", 200))
    spawn_probs_dict = order_config["spawn_probs"]

    n_recipes = len(recipe_results)
    spawn_probs_np = _np.zeros(n_recipes, dtype=_np.float32)
    for name, prob in spawn_probs_dict.items():
        idx = recipe_results.index(name)
        spawn_probs_np[idx] = prob

    assert _np.all(spawn_probs_np >= 0), "All spawn probabilities must be >= 0"
    assert float(_np.sum(spawn_probs_np)) <= 1.0 + 1e-6, (
        f"spawn_probs must sum to <= 1.0, got {float(_np.sum(spawn_probs_np))}"
    )
    assert float(_np.sum(spawn_probs_np)) > 0, "At least one spawn probability must be > 0"

    def tick(state, scope_config):
        """Advance order timers: countdown, expiry, and probabilistic spawning."""
        import dataclasses

        from cogrid.backend._dispatch import get_backend

        if "overcooked.order_recipe" not in state.extra_state:
            return state

        new_extra = dict(state.extra_state)

        order_recipe = new_extra["overcooked.order_recipe"]
        order_timer = new_extra["overcooked.order_timer"]
        order_n_expired = new_extra["overcooked.order_n_expired"]

        max_active = order_recipe.shape[0]

        # (1) Decrement active order timers
        active = order_recipe != -1
        new_order_timer = xp.where(active, order_timer - 1, order_timer)

        # (2) Clear expired orders (timer reached 0)
        expired = active & (new_order_timer <= 0)
        order_recipe = xp.where(expired, -1, order_recipe)
        new_order_timer = xp.where(expired, 0, new_order_timer)
        order_n_expired = order_n_expired + xp.sum(expired).astype(xp.int32)

        # (3) Probabilistic spawn per empty slot
        cdf = xp.cumsum(spawn_probs_np)  # (n_recipes,)

        # If there are no empty slots, we can skip the probabilistic spawn step
        if get_backend() == "jax":
            import jax

            key, subkey = jax.random.split(state.rng_key)
            rolls = jax.random.uniform(subkey, shape=(max_active,))
        else:
            # Derive from the key and advance it, mirroring the JAX branch.
            seed = 42 if state.rng_key is None else int(state.rng_key)
            rng = _np.random.default_rng(seed)
            key = int(rng.integers(0, 2**63 - 1))
            rolls = xp.array(rng.uniform(size=(max_active,)), dtype=xp.float32)

        # hit[i, r] = True if slot i's roll falls in recipe r's CDF bucket
        hit = rolls[:, None] < cdf[None, :]  # (max_active, n_recipes)
        any_hit = xp.any(hit, axis=1)  # did this slot spawn?
        sampled_recipe = xp.argmax(hit.astype(xp.int32), axis=1)

        # (4) Handle the case where no orders spawn but there are empty slots
        empty = order_recipe == -1
        force_spawn = xp.all(empty) & ~xp.any(any_hit)
        fallback_recipe = xp.argmax(
            (rolls[0] < cdf / cdf[-1]).astype(xp.int32)
        )
        fallback_slot = xp.arange(max_active) == 0
        spawn_mask = empty & (any_hit | (force_spawn & fallback_slot))
        sampled_recipe = xp.where(
            force_spawn & fallback_slot, fallback_recipe, sampled_recipe
        )

        order_recipe = xp.where(spawn_mask, sampled_recipe, order_recipe)
        new_order_timer = xp.where(spawn_mask, time_limit, new_order_timer)

        new_extra["overcooked.order_recipe"] = order_recipe
        new_extra["overcooked.order_timer"] = new_order_timer
        new_extra["overcooked.order_n_expired"] = order_n_expired

        return dataclasses.replace(state, extra_state=new_extra, rng_key=key)

    return tick

def register_layouts(
    layout_name: str,
    menu_name: str,
    max_orders_active: int = 3,
    time_limit: int = ORDER_TIME_LIMIT,
    tip_coefficient: float = 0.0,
):
    """
    Register all layouts found in the layout directory with the cogrid registry. 

    Args:
        layout_name: The name of the layout to register.
        menu_name: The name of the menu to register.
        max_orders_active: The maximum number of active orders allowed at any time.
        time_limit: The time limit for each order.
        tip_coefficient: The coefficient for the tip based on remaining time.
    """
    interactions.branch_place_on_consume = least_time
    layout_contents = read_layout_file(layout_name)
    menu_probabilities = read_menu_file(menu_name)

    results = [r.result for r in v2_objects.OPEN_POT_RECIPES]
    order_cfg = {
        "spawn_probs": menu_probabilities,
        "max_active": max_orders_active,
        "time_limit": time_limit,
    }

    layouts.register_layout(layout_name, layout_contents)
    cfg = copy.deepcopy(_v2_base_config)
    for k in ("target_recipes", "resample_on_delivery"):
        cfg.pop(k, None)
    cfg["grid"] = {"layout": layout_name}
    cfg["interactions"] = []
    cfg["orders"] = order_cfg
    cfg["rewards"] = [
        *_v2_shaping_rewards,
        OrderDeliveryReward(
            coefficient=20.0,
            common_reward=True,
            order_time_limit=time_limit,
            tip_coefficient=tip_coefficient
        ),
        ExpiredOrderPenalty(coefficient=-20.0)
    ]
    cfg["tick_fn"] = build_order_tick(order_cfg, recipe_results=results)
    cfg["extra_state_init_fn"] = functools.partial(build_order_extra_state, order_cfg)
    cfg["render_hud_fn"] = build_order_hud_fn(order_cfg)
    cfg["max_steps"] = 900

    print(f"Registering layout: {layout_name}")
    registry.register(f"OvercookedV2-{layout_name}-{menu_name}", functools.partial(_make_v2_env, config=cfg))
