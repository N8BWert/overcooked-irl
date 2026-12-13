"""
This is the first stage in the self-play curriculum learning pipeline.  In this
stage, we train a team of agents in the kitchen with no time limit on the orders
and a single order at a time.  This should be (ideally) the easiest stage in the
curriculum so the agent should be able to learn the basic skills of the game
here.
"""

import copy
import functools

import cogrid.core.pipeline.interactions as interactions
from cogrid.backend import xp
from cogrid.core.grid import layouts
from cogrid.envs import _make_v2_env, _v2_base_config, registry
from cogrid.envs.overcooked import v2_objects
from cogrid.envs.overcooked.config import (
    build_order_extra_state,
    build_order_hud_fn,
)
from cogrid.envs.overcooked.rewards import TargetRecipeDeliveryReward

from common.rewards import (
    OrderDeliveryReward,
    RecipeIngredientInPotReward,
    RecipeIngredientPickupReward,
    RecipeSoupInDishReward,
    TargetOrderDeliveryReward,
)
from common.utilities import least_time, read_layout_file, read_menu_file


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

        # (1) Probabilistic spawn per empty slot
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
        sampled_recipe = xp.argmax(hit.astype(xp.int32), axis=1)

        # (2) Handle the case where no orders spawn but there are empty slots
        empty = order_recipe == -1
        force_spawn = xp.all(empty)
        fallback_recipe = xp.argmax(
            (rolls[0] < cdf / cdf[-1]).astype(xp.int32)
        )
        fallback_slot = xp.arange(max_active) == 0
        spawn_mask = empty & (force_spawn & fallback_slot)
        sampled_recipe = xp.where(
            force_spawn & fallback_slot, fallback_recipe, sampled_recipe
        )

        order_recipe = xp.where(spawn_mask, sampled_recipe, order_recipe)
        new_order_timer = xp.where(spawn_mask, time_limit, order_timer)

        new_extra["overcooked.order_recipe"] = order_recipe
        new_extra["overcooked.order_timer"] = new_order_timer
        new_extra["overcooked.order_n_expired"] = order_n_expired

        return dataclasses.replace(state, extra_state=new_extra, rng_key=key)

    return tick

def register_no_deadline_layout_with_menu(
    layout_name: str,
    menu_name: str,
    menu: dict[str, float],
    target_recipes: list[str] | None = None,
) -> str:
    """
    Register a layout with a single order and no time limit on the orders. 

    Args:
        layout_name: The name of the layout file (without extension).
        menu: A dictionary mapping recipe names to spawn probabilities.
    Returns:
        The name of the registered layout.
    """
    interactions.branch_place_on_consume = least_time
    layout_contents = read_layout_file(layout_name)

    results = [r.result for r in v2_objects.OPEN_POT_RECIPES]
    order_cfg = {
        "spawn_probs": menu,
        "max_active": 3,
        "time_limit": 100000,
    }

    layouts.register_layout(f"{layout_name}-{menu_name}", layout_contents)
    cfg = copy.deepcopy(_v2_base_config)
    for k in ("target_recipes", "resample_on_delivery"):
        cfg.pop(k, None)
    cfg["grid"] = {"layout": f"{layout_name}-{menu_name}"}
    cfg["interactions"] = []
    cfg["orders"] = order_cfg
    cfg["rewards"] = [
        RecipeIngredientPickupReward(coefficient=0.01, common_reward=True),
        RecipeIngredientInPotReward(coefficient=0.1, common_reward=True),
        RecipeSoupInDishReward(coefficient=0.3, common_reward=True),
        OrderDeliveryReward(
            coefficient=10.0,
            penalize_incorrect=False,
            common_reward=True,
            order_time_limit=100000,
            tip_coefficient=0.0
        ),
        TargetOrderDeliveryReward(
            coefficient=10.0,
            target_recipes=target_recipes or [],
            common_reward=True,
            penalize_incorrect=False,
        )
    ]
    cfg["tick_fn"] = build_order_tick(order_cfg, recipe_results=results)
    cfg["extra_state_init_fn"] = functools.partial(build_order_extra_state, order_config=order_cfg)
    cfg["render_hud_fn"] = build_order_hud_fn(order_cfg)
    cfg["max_steps"] = 900
    cfg["local_view_radius"] = 2
    cfg["features"] = ["local_view", "object_distances"]

    print(f"Registering layout {layout_name} with custom menu and no time limit on orders.")
    name = f"OvercookedV2-{layout_name}-{menu_name}-no-deadline"
    registry.register(name, functools.partial(_make_v2_env, config=cfg))
    return name

def register_no_deadline_layout(
    layout_name: str,
    menu_name: str
) -> str:
    """
    Register a layout with a single order and no time limit on the orders. 

    Args:
        layout_name: The name of the layout file (without extension).
        menu_name: The name of the menu file (without extension).
    Returns:
        The name of the registered layout.
    """
    menu_probabilities = read_menu_file(menu_name)
    return register_no_deadline_layout_with_menu(layout_name, menu_name, menu_probabilities)

