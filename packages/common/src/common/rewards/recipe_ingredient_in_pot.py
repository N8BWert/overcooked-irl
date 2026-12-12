"""
A shaping reward for adding an ingredient to a pot, where the ingredient is part of a recipe
that is currently active in the order queue.
"""

from cogrid.backend import xp
from cogrid.core.pipeline.rewards import Reward, _compute_fwd_positions


class RecipeIngredientInPotReward(Reward):
    """
    Reward for adding an ingredient to a pot when the resulting pot
    contents are a valid partial recipe for at least one active order.

    Parameters:
    -----------
    coefficient: float
        Reward magnitude (default 0.1)
    """

    def __init__(self, **kw):
        super().__init__(**kw)

    def compute(self, prev_state, state, actions, reward_config):
        type_ids = reward_config["type_ids"]
        n_agents = reward_config["n_agents"]
        coefficient = self.get_coefficient(state)

        is_interact = actions == reward_config["action_pickup_drop_idx"]
        held = prev_state.agent_inv[:, 0]
        has_ingredient = held != -1

        _, fwd_r, fwd_c, in_bounds, fwd_types = _compute_fwd_positions(
            prev_state
        )
        faces_pot = fwd_types == type_ids["open_pot"]
        mask = is_interact & has_ingredient & faces_pot & in_bounds

        pot_positions = prev_state.open_pot_positions
        pot_contents = prev_state.open_pot_contents
        if pot_positions.shape[0] == 0:
            return xp.zeros(n_agents, dtype=xp.float32)

        agent_fwd = xp.stack([fwd_r, fwd_c], axis=1)
        pos_match = xp.all(
            pot_positions[None, :, :] == agent_fwd[:, None, :],
            axis=2,
        )
        pot_idx = xp.argmax(pos_match, axis=1)

        # Check that the interaction actually added the held ingredient.
        prev_pot_contents = pot_contents[pot_idx]
        next_pot_contents = state.open_pot_contents[pot_idx]
        ingredient_added = (
            xp.sum(next_pot_contents == held[:, None], axis=1)
            > xp.sum(prev_pot_contents == held[:, None], axis=1)
        )

        # Check that the pot had room before the interaction.
        has_capacity = xp.sum(prev_pot_contents != -1, axis=1) < pot_contents.shape[1]

        # Get ingredient requirements for every recipe.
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

        # Compare the resulting pot contents against each active recipe.
        #
        # For each agent, order, and ingredient slot in that order's recipe,
        # count how many matching ingredients are in the pot.
        pot_counts = xp.sum(
            next_pot_contents[:, None, :, None]
            == ordered_ingredients[None, :, None, :],
            axis=2,
        )

        # Count how many times each ingredient appears in each recipe.
        recipe_counts = xp.sum(
            ordered_ingredients[:, :, None]
            == ordered_ingredients[:, None, :],
            axis=2,
        )

        # A pot is compatible with a recipe if the number of occurrences
        # of every required ingredient does not exceed that recipe's count.
        compatible_slots = pot_counts <= recipe_counts[None, :, :]

        # All slots must be compatible, and the order must be active.
        compatible = xp.all(compatible_slots, axis=2)
        compatible_with_active_order = xp.any(
            compatible & active_orders[None, :],
            axis=1,
        )
        mask = (
            mask
            & xp.any(pos_match, axis=1)
            & ingredient_added
            & has_capacity
            & compatible_with_active_order
        )
        return mask.astype(xp.float32) * coefficient

