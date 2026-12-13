"""
A shaping reward for picking up an ingredient that is part of a recipe
that is part of a currently active order in the order queue.
"""

from cogrid.backend import xp
from cogrid.core.pipeline.rewards import Reward, _compute_fwd_positions


class RecipeIngredientPickupReward(Reward):
    """
    Reward for picking up an ingredient that is part of a recipe that is
    currently active in the order queue.

    Parameters:
    -----------
    coefficient: float
        Reward magnitude (default 0.1)
    """

    def __init__(self, **kw):
        super().__init__(**kw)

    def compute(self, prev_state, state, actions, reward_config):
        type_ids = reward_config["type_ids"]
        coefficient = self.get_coefficient(state)

        is_interact = actions == reward_config["action_pickup_drop_idx"]
        hands_were_empty = prev_state.agent_inv[:, 0] == -1
        held = state.agent_inv[:, 0]

        _, _, _, in_bounds, fwd_types = _compute_fwd_positions(prev_state)
        ingredient_stacks = xp.asarray(
            [
                type_ids["onion_stack"],
                type_ids["tomato_stack"],
                type_ids["broccoli_stack"],
                type_ids["mushroom_stack"],
            ]
        )
        faces_ingredient_stack = xp.any(
            fwd_types[:, None] == ingredient_stacks[None, :],
            axis=1,
        )
        mask = is_interact & hands_were_empty & faces_ingredient_stack & in_bounds

        static_tables = reward_config["static_tables"]
        recipe_ingredients = static_tables.get(
            "open_pot_recipe_ingredients",
            static_tables.get("recipe_ingredients"),
        )
        if recipe_ingredients is None:
            raise KeyError(
                "Missing open pot recipe ingredient table in reward_config"
            )
        orders = prev_state.order_recipe
        active_orders = orders >= 0
        ordered_ingredients = recipe_ingredients[xp.maximum(orders, 0)]
        picked_up_ordered_ingredient = xp.any(
            (ordered_ingredients[None, :, :] == held[:, None, None])
            & active_orders[None, :, None],
            axis=(1, 2),
        )

        return (
            mask & picked_up_ordered_ingredient
        ).astype(xp.float32) * coefficient
