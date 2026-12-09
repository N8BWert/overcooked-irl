"""
Additional reward for successfully delivering a target recipe
for an active order.
"""

from cogrid.backend import xp
from cogrid.core.pipeline.rewards import Reward, _compute_fwd_positions

from common import ORDER_TIME_LIMIT


class TargetOrderDeliveryReward(Reward):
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
        target_recipes: list[str] | None = None,
        **kw
    ):
        super().__init__(**kw)
        self.target_recipes = tuple(target_recipes or ())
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

        target_consumed = xp.zeros_like(consumed)
        if self.target_recipes:
            static_tables = reward_config["static_tables"]
            recipe_results = static_tables.get(
                "open_pot_recipe_result",
                static_tables.get("recipe_result"),
            )
            if recipe_results is None:
                raise KeyError("Missing recipe result table in reward_config['static_tables']")

            target_result_ids = xp.array(
                [type_ids[name] for name in self.target_recipes],
                dtype=xp.int32,
            )
            consumed_recipe_results = recipe_results[xp.maximum(prev_state.order_recipe, 0)]
            is_target_recipe = xp.any(
                consumed_recipe_results[:, None] == target_result_ids[None, :],
                axis=1,
            )
            target_consumed = consumed & is_target_recipe

        any_target_consumed = xp.any(target_consumed) & any_delivery
        total = xp.where(any_target_consumed, coef, xp.float32(0.0))
        if self.tip_coefficient:
            remaining = prev_state.order_timer[xp.argmax(target_consumed)].astype(xp.float32)
            total = total + xp.where(any_target_consumed, remaining / self.order_time_limit * self.tip_coefficient, xp.float32(0.0))
        if self.penalize_incorrect:
            total = total - xp.where(any_delivery & ~any_consumed, coef, xp.float32(0.0))
        return xp.full(n_agents, total, dtype=xp.float32)
