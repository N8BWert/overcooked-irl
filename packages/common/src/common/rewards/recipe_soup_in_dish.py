"""
A shaping reward for plating soup that matches an active order
"""

from cogrid.backend import xp
from cogrid.core.pipeline.rewards import Reward, _compute_fwd_positions


class RecipeSoupInDishReward(Reward):
    """
    Shaping reward for plating soup that matches an active order. 

    Parameters
    -----------
    coefficient: float
        Reward magnitude (default 0.1) 
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def compute(self, prev_state, state, actions, reward_config):
        type_ids = reward_config["type_ids"]
        n_agents = reward_config["n_agents"]
        coefficient = self.get_coefficient(state)

        is_interact = actions == reward_config["action_pickup_drop_idx"]
        holds_plate = prev_state.agent_inv[:, 0] == type_ids["plate"]
        _, fwd_r, fwd_c, in_bounds, fwd_types = _compute_fwd_positions(prev_state)
        faces_pot = fwd_types == type_ids["open_pot"]
        mask = is_interact & holds_plate & faces_pot & in_bounds

        pot_positions = prev_state.open_pot_positions
        if pot_positions.shape[0] == 0:
            return xp.zeros(n_agents, dtype=xp.float32)

        agent_fwd = xp.stack([fwd_r, fwd_c], axis=1)
        pos_match = xp.all(
            pot_positions[None, :, :] == agent_fwd[:, None, :],
            axis=2,
        )
        pot_idx = xp.argmax(pos_match, axis=1)
        pot_ready = prev_state.open_pot_timer[pot_idx] == 0
        pot_has_contents = xp.any(prev_state.open_pot_contents[pot_idx] != -1, axis=1)

        static_tables = reward_config["static_tables"]
        recipe_results = static_tables.get(
            "open_pot_recipe_result",
            static_tables.get("recipe_result"),
        )
        if recipe_results is None:
            raise KeyError("Missing open pot recipe result table in reward_config")

        orders = prev_state.order_recipe
        active_orders = orders >= 0
        ordered_results = recipe_results[xp.maximum(orders, 0)]
        picked_up_ordered_soup = xp.any(
            (ordered_results[None, :] == state.agent_inv[:, 0, None])
            & active_orders[None, :],
            axis=1,
        )
        mask = (
            mask
            & xp.any(pos_match, axis=1)
            & pot_ready
            & pot_has_contents
            & picked_up_ordered_soup
        )

        return mask.astype(xp.float32) * coefficient
