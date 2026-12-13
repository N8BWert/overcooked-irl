"""Check canonical intent labels while preserving legacy Manager semantics."""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from ha2.build_intent_vector import open_task_models
from ha2.world import INGREDIENTS, World
from intent_predictor import HORIZON, MOVES, OBSERVATION, OBSERVATION_VERSION, TASKS
from intent_predictor.samples import LABEL_VERSION, MOTION_VERSION, _task


class ItemPriorityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.world = World("kitchen", "menu1", feature_version=3)

    @classmethod
    def tearDownClass(cls):
        cls.world.env.close()

    def prepare(self, terrain, item=0, held=-1):
        world = self.world
        world.order_mask = False
        world.reset(seed=0)
        state = world.state
        face = next(
            tuple(p)
            for p in np.argwhere(state.object_type_map == world.ids["counter"])
            if p[1] > 0 and state.object_type_map[p[0], p[1] - 1] == 0
        )
        start = (face[0], face[1] - 1)
        partner = next(tuple(p) for p in np.argwhere(world.floor) if tuple(p) != start)
        otm, osm = state.object_type_map.copy(), state.object_state_map.copy()
        otm[face], osm[face] = terrain, item
        world.env._env_state = replace(
            state,
            object_type_map=otm,
            object_state_map=osm,
            agent_pos=np.asarray([start, partner], dtype=np.int32),
            agent_dir=np.asarray([0, 0], dtype=np.int32),
            agent_inv=np.asarray([[held], [-1]], dtype=np.int32),
        )
        world.floor = otm == 0
        world.distances.clear()
        return face

    def assert_pickup(self, name, source, expected):
        world = self.world
        terrain = world.ids["counter" if source == "counter" else name + source]
        item = world.ids[name] if source == "counter" else 0
        face = self.prepare(terrain, item)
        before = world.state
        goals = [world.targets(0, task) for task in range(len(world.tasks))]
        world.step([4, 6])
        after = int(world.state.agent_inv[0, 0])
        self.assertEqual(after, world.ids[name])
        self.assertEqual(_task(world, -1, after, face, terrain), expected)
        completed = [
            world.tasks[t]
            for t, targets in enumerate(goals)
            if world.completed(0, t, before, targets, 4)
        ]
        manager_expected = [expected]
        if source == "counter" and name in (*INGREDIENTS, "plate"):
            manager_expected.append("get_from_counter")
        self.assertEqual(completed, manager_expected)

    def test_items_have_one_intent_label_despite_manager_counter_overlap(self):
        for name in (*INGREDIENTS, "plate"):
            for source in ("counter", "_stack", ""):
                with self.subTest(item=name, source=source):
                    self.assert_pickup(name, source, f"get_{name}")

    def test_all_twenty_soups_have_only_the_counter_task(self):
        self.assertEqual(len(self.world.recipes), 20)
        for recipe in self.world.recipes:
            with self.subTest(soup=recipe.result):
                self.assert_pickup(recipe.result, "counter", "get_from_counter")

    def test_empty_counter_and_occupied_hands_have_no_pickup_task(self):
        world = self.world
        task = world.tasks.index("get_from_counter")
        self.prepare(world.ids["counter"])
        self.assertEqual(world.targets(0, task), [])
        self.prepare(world.ids["counter"], world.recipe_ids[0], world.ids["plate"])
        self.assertEqual(world.targets(0, task), [])

    def test_counter_soup_still_respects_active_order_filter(self):
        world = self.world
        face = self.prepare(world.ids["counter"], world.recipe_ids[0])
        extra = {k: v.copy() for k, v in world.state.extra_state.items()}
        extra["overcooked.order_recipe"][:] = 1
        extra["overcooked.order_timer"][:] = 100
        world.env._env_state = replace(world.state, extra_state=extra)
        task = world.tasks.index("get_from_counter")
        self.assertEqual(world.targets(0, task), [face])
        world.order_mask = True
        world._cache.clear()
        self.assertEqual(world.targets(0, task), [])
        world.order_mask = False

    def test_put_on_counter_remains_valid_for_every_portable_item(self):
        world = self.world
        for item in [
            *(world.ids[x] for x in (*INGREDIENTS, "plate")),
            *world.recipe_ids,
        ]:
            with self.subTest(item=item):
                face = self.prepare(world.ids["counter"], held=item)
                before = world.state
                task = world.tasks.index("put_on_counter")
                goals = world.targets(0, task)
                world.step([4, 6])
                self.assertEqual(int(world.state.agent_inv[0, 0]), -1)
                self.assertEqual(
                    _task(world, item, -1, face, world.ids["counter"]), "put_on_counter"
                )
                self.assertTrue(world.completed(0, task, before, goals, 4))

    def test_floor_drops_and_failed_interactions_stay_unrecognized(self):
        world = self.world
        plate = world.ids["plate"]
        self.assertIsNone(_task(world, plate, -1, (-1, -1), 0))
        self.assertIsNone(_task(world, plate, plate, (-1, -1), world.ids["counter"]))

    def test_manager_and_intentnet_keep_the_same_seventeen_outputs(self):
        self.prepare(self.world.ids["counter"])
        self.assertEqual(tuple(self.world.tasks), TASKS)
        self.assertEqual(len(TASKS), 17)
        self.assertEqual(self.world.manager_obs(0).shape, (OBSERVATION,))
        self.world.check_specification({"environment": self.world.specification()})

    def test_legacy_manager_source_does_not_require_intent_label_semantics(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("ha2.build_intent_vector.MaskablePPO.load") as manager_loader,
            patch("ha2.build_intent_vector.PPO.load") as worker_loader,
        ):
            root = Path(directory)
            manager, worker, intent = open_task_models(
                {"intent_source": "ground-truth", "intent_baseline": root}
            )
            manager_loader.assert_called_once_with(root / "manager", device="cpu")
            worker_loader.assert_called_once_with(root / "worker", device="cpu")
            self.assertIs(manager, manager_loader.return_value)
            self.assertIs(worker, worker_loader.return_value)
            self.assertIsNone(intent)

    def test_old_or_reordered_intent_labels_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "intent.pt"
            for version, tasks in (
                ("next-successful-interaction-v2-unknown-tail", TASKS),
                (LABEL_VERSION, TASKS[::-1]),
            ):
                with self.subTest(version=version, tasks=tasks):
                    torch.save(
                        {
                            "horizon": HORIZON,
                            "moves": MOVES,
                            "tasks": tasks,
                            "label_version": version,
                            "motion_version": MOTION_VERSION,
                            "observation_version": OBSERVATION_VERSION,
                            "state_dict": {},
                        },
                        path,
                    )
                    with self.assertRaisesRegex(ValueError, "label definition"):
                        open_task_models(
                            {"intent_source": "intent", "intent_path": path}
                        )


if __name__ == "__main__":
    unittest.main()
