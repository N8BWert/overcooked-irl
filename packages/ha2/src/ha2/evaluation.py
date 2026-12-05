"""Count orders at their actual spawn, expiry, and delivery events."""

import importlib

import numpy as np


class OrderAudit:
    """Observe the pipeline without changing states, rewards, or random draws."""

    def __init__(self, world):
        self.world = world
        self.pipeline = importlib.import_module("cogrid.core.pipeline.step")
        self.interactions = importlib.import_module("cogrid.core.pipeline.interactions")

    def reset(self):
        self.counts = np.zeros((3, len(self.world.recipes)), dtype=int)
        self.deliveries = self.wrong = 0
        self.players = [0, 0]
        for recipe in self.world.extra("order_recipe"):
            if recipe >= 0:
                self.counts[0, recipe] += 1

    def __enter__(self):
        self.process = self.pipeline.process_interactions
        self.run = self.interactions._run_interactions
        self.pipeline.process_interactions = self.after_tick
        self.interactions._run_interactions = self.after_interaction
        self.reset()
        return self

    def __exit__(self, *args):
        self.pipeline.process_interactions = self.process
        self.interactions._run_interactions = self.run

    def after_tick(self, state, *args, **kwargs):
        before = self.world.extra("order_recipe")
        expired = (before >= 0) & (self.world.extra("order_timer") <= 1)
        current = state.extra_state["overcooked.order_recipe"]
        for recipe in before[expired]:
            self.counts[2, recipe] += 1
        for recipe in current[((before < 0) | expired) & (current >= 0)]:
            self.counts[0, recipe] += 1
        return self.process(state, *args, **kwargs)

    def after_interaction(self, state, agent, row, col, *args, **kwargs):
        result = self.run(state, agent, row, col, *args, **kwargs)
        before = state.extra_state["overcooked.order_recipe"]
        after = result.extra_state["overcooked.order_recipe"]
        consumed = (before >= 0) & (after < 0)
        for recipe in before[consumed]:
            self.counts[1, recipe] += 1
            self.players[agent] += 1
        delivered = (
            kwargs["action"] == 4
            and state.agent_inv[agent, 0] in self.world.recipe_ids
            and result.agent_inv[agent, 0] == -1
            and state.object_type_map[row, col] == self.world.ids["open_delivery_zone"]
        )
        if delivered:
            self.deliveries += 1
            self.wrong += int(not consumed.any())
        return result

    def report(self):
        per_recipe = {}
        for index, recipe in enumerate(self.world.recipes):
            arrived, fulfilled, expired = map(int, self.counts[:, index])
            active = int(np.sum(self.world.extra("order_recipe") == index))
            assert arrived == fulfilled + expired + active
            per_recipe[recipe.result] = {
                "arrived": arrived,
                "fulfilled": fulfilled,
                "expired": expired,
                "active": active,
            }
        arrived, fulfilled, expired = map(int, self.counts.sum(axis=1))
        return {
            "orders": per_recipe,
            "deliveries": fulfilled,
            "deliveries_by_player": self.players.copy(),
            "deliveries_by_recipe": {
                name: row["fulfilled"] for name, row in per_recipe.items()
            },
            "arrived_orders": arrived,
            "fulfilled_orders": fulfilled,
            "expired_orders": expired,
            "active_orders": arrived - fulfilled - expired,
            "physical_deliveries": self.deliveries,
            "incorrect_deliveries": self.wrong,
            "completion_rate": fulfilled / arrived if arrived else None,
            "resolved_completion_rate": fulfilled / (fulfilled + expired)
            if fulfilled + expired
            else None,
            "delivery_accuracy": fulfilled / self.deliveries
            if self.deliveries
            else None,
        }
