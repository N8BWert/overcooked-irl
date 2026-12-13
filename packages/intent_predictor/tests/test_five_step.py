"""Five-step targets, checkpoint compatibility, and HA2 consumer integration."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from ha2.build_intent_vector import (
    _next_steps,
    build_intent_vector,
    open_task_models,
)
from intent_predictor import (
    HORIZON,
    MOVES,
    OBSERVATION,
    OBSERVATION_VERSION,
    TASKS,
    IntentNet,
    suffix_width,
)
from intent_predictor.evaluate import main as evaluate_checkpoint
from intent_predictor.samples import LABEL_VERSION, MOTION_VERSION, _moves
from intent_predictor.train_intent import evaluate, parse_args
from intent_predictor.train_intent import main as train


def checkpoint(net):
    return {
        "state_dict": net.state_dict(),
        "horizon": HORIZON,
        "moves": MOVES,
        "tasks": TASKS,
        "label_version": LABEL_VERSION,
        "motion_version": MOTION_VERSION,
        "observation_version": OBSERVATION_VERSION,
    }


class FiveStepTests(unittest.TestCase):
    def test_network_and_partner_vector_have_five_normalized_distributions(self):
        net = IntentNet()
        observations = torch.randn(2, OBSERVATION)
        task, motion = net(observations)
        self.assertEqual(HORIZON, 5)
        self.assertEqual(task.shape, (2, len(TASKS)))
        self.assertEqual(motion.shape, (2, 5, len(MOVES)))
        self.assertEqual(
            [suffix_width(k) for k in ("task", "motion", "both")], [17, 20, 37]
        )
        # The prediction path must need only the current observations.
        world = SimpleNamespace(manager_obs=lambda agent: observations[agent].numpy())
        for feed, width in (("task", 17), ("motion", 20), ("both", 37)):
            with self.subTest(feed=feed):
                expected = net.manager_suffix(observations, feed)
                result = build_intent_vector(world, intent=net, feed=feed)
                self.assertEqual(result.shape, (2, width))
                np.testing.assert_allclose(result, expected[::-1])
        result = build_intent_vector(world, intent=net)
        np.testing.assert_allclose(result[:, :17].sum(1), 1, atol=1e-6)
        np.testing.assert_allclose(
            result[:, 17:].reshape(2, 5, 4).sum(-1), 1, atol=1e-6
        )

    def test_worker_lookahead_uses_five_states_and_restores_the_live_world(self):
        original = SimpleNamespace(tick=0)
        env = SimpleNamespace(_env_state=original)
        env._step_fn = lambda _, state, actions: (
            None,
            SimpleNamespace(tick=state.tick + 1),
            None,
            None,
            None,
            None,
        )
        world = SimpleNamespace(
            env=env,
            worker_obs=lambda agent, task: np.array([env._env_state.tick, agent, task]),
            wait=16,
            targets=lambda agent, task: [(0, 0)],
        )
        full = np.array([[0.1, 0.2, 0.3, 0.2, 0.2, 0, 0], [0, 0, 0, 0, 1, 0, 0]])
        with patch(
            "ha2.build_intent_vector._worker_probs", return_value=full
        ) as worker:
            result = _next_steps(world, object(), np.array([3, 4]))
        self.assertEqual(worker.call_count, 5)
        for offset, call in enumerate(worker.call_args_list):
            np.testing.assert_array_equal(
                call.args[1], [[offset, 0, 3], [offset, 1, 4]]
            )
        np.testing.assert_allclose(
            result.reshape(2, 5, 4),
            np.repeat(
                np.array([[[0.125, 0.25, 0.375, 0.25]], [[0.25] * 4]]), 5, axis=1
            ),
        )
        self.assertIs(env._env_state, original)
        with (
            patch(
                "ha2.build_intent_vector._worker_probs",
                side_effect=[full, RuntimeError("stopped")],
            ),
            self.assertRaisesRegex(RuntimeError, "stopped"),
        ):
            _next_steps(world, object(), np.array([3, 4]))
        self.assertIs(env._env_state, original)

    def test_evaluation_rejects_broadcastable_target_horizon_mismatch(self):
        data = {
            "obs": np.zeros((2, OBSERVATION), dtype=np.float32),
            "task": np.array([0, 1]),
            "motion": np.zeros((2, 1), dtype=np.int64),
        }
        with self.assertRaisesRegex(ValueError, "horizons differ"):
            evaluate(IntentNet(), data)

    def test_nonmovement_has_no_direction_score(self):
        data = {
            "obs": np.zeros((2, OBSERVATION), dtype=np.float32),
            "task": np.array([0, 1]),
            "motion": np.full((2, HORIZON), -1, dtype=np.int64),
        }
        scores, _, _ = evaluate(IntentNet(), data)
        self.assertEqual(scores["motion_support"], 0)
        self.assertIsNone(scores["motion_accuracy"])
        self.assertEqual(scores["motion_accuracy_by_offset"], [None] * HORIZON)

    def test_saved_model_round_trip_for_consumer(self):
        net = IntentNet()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "intent.pt"
            torch.save(checkpoint(net), path)
            _, _, restored = open_task_models(
                {"intent_source": "intent", "intent_path": path}
            )
        observations = torch.randn(2, OBSERVATION)
        for before, after in zip(net(observations), restored(observations)):
            torch.testing.assert_close(before, after, rtol=0, atol=0)

    def test_changed_manager_features_require_a_matching_input_version(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "seed_0").mkdir()
            path = root / "seed_0" / "intent.pt"
            saved = checkpoint(IntentNet())
            saved.pop("observation_version")
            torch.save(saved, path)
            with self.assertRaisesRegex(ValueError, "observation definition"):
                open_task_models({"intent_source": "intent", "intent_path": path})
            with (
                patch("sys.argv", ["evaluate", "--experiment", str(root)]),
                self.assertRaisesRegex(ValueError, "observation definition"),
            ):
                evaluate_checkpoint()

    def test_incompatible_motion_checkpoints_are_rejected_by_both_loaders(self):
        for override in ({"horizon": 1}, {"horizon": None}, {"moves": MOVES[::-1]}):
            with (
                self.subTest(override=override),
                tempfile.TemporaryDirectory() as folder,
            ):
                root = Path(folder)
                (root / "seed_0").mkdir()
                path = root / "seed_0" / "intent.pt"
                torch.save({**checkpoint(IntentNet()), **override}, path)
                with self.assertRaisesRegex(ValueError, "five-step four-direction"):
                    open_task_models({"intent_source": "intent", "intent_path": path})
                with (
                    patch("sys.argv", ["evaluate", "--experiment", str(root)]),
                    self.assertRaisesRegex(ValueError, "five-step four-direction"),
                ):
                    evaluate_checkpoint()

    def test_consumer_rejects_a_truncated_direction_vector(self):
        world = SimpleNamespace(manager_obs=lambda agent: np.zeros(OBSERVATION))
        net = SimpleNamespace(manager_suffix=lambda obs, feed: np.zeros((2, 21)))
        with self.assertRaisesRegex(ValueError, "37-value"):
            build_intent_vector(world, intent=net)

    def test_motion_horizon_is_not_a_training_option(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_args(["--horizon", "1"])

    def test_training_checkpoint_reloads_for_evaluation_and_ha2(self):
        people = [
            {
                "source_file": f"gameplay-{i:02d}.json",
                "source_sha256": f"source-{i}",
                "episode_id": f"gameplay-{i:02d}.json:0",
                "episode_sha256": f"episode-{i}",
                "layout": "kitchen",
                "menu": "menu1",
                "seed": i,
                "agent": agent,
                "obs": np.zeros((4, OBSERVATION), dtype=np.float32),
                "task": np.array([0, 1, -1, 0]),
                "event_step": np.array([0, 1, -1, 3]),
                "events": np.array([0, 1, 0]),
                "motion": np.array([_moves([0, 4, 1, 3], t) for t in range(4)]),
            }
            for i in range(10)
            for agent in (0, 1)
        ]
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            root = Path(folder) / "run"
            with patch("intent_predictor.train_intent.collect", return_value=people):
                train(["--output", str(root), "--epochs", "2", "--batch", "8"])
            manifest = json.loads((root / "splits.json").read_text())
            self.assertEqual(manifest["horizon"], 5)
            self.assertEqual(manifest["motion_version"], MOTION_VERSION)
            path = root / "seed_0" / "intent.pt"
            saved = torch.load(path, weights_only=True)
            self.assertEqual(saved["state_dict"]["motion_head.weight"].shape, (20, 128))
            _, _, net = open_task_models(
                {"intent_source": "intent", "intent_path": path}
            )
            self.assertEqual(net(torch.zeros(2, OBSERVATION))[1].shape, (2, 5, 4))
            output = root / "reload.json"
            with (
                patch("intent_predictor.evaluate.collect", return_value=people),
                patch(
                    "sys.argv",
                    ["evaluate", "--experiment", str(root), "--output", str(output)],
                ),
            ):
                evaluate_checkpoint()
            expected = json.loads((root / "seed_0" / "metrics.json").read_text())
            self.assertEqual(json.loads(output.read_text()), expected["splits"]["test"])
            bundled = root / "intent.pt"
            path.rename(bundled)
            bundled_output = root / "bundled_reload.json"
            with (
                patch("intent_predictor.evaluate.collect", return_value=people),
                patch(
                    "sys.argv",
                    [
                        "evaluate",
                        "--experiment",
                        str(root),
                        "--checkpoint",
                        str(bundled),
                        "--output",
                        str(bundled_output),
                    ],
                ),
            ):
                evaluate_checkpoint()
            self.assertEqual(
                json.loads(bundled_output.read_text()), expected["splits"]["test"]
            )


class ReplayEnvironmentTests(unittest.TestCase):
    def test_recorded_deadline_is_independent_of_live_environment(self):
        from cogrid.envs import registry
        from ha2.world import World
        from intent_predictor.samples import _world

        live = World("kitchen", "menu1")
        registered = registry.ENVIRONMENT_REGISTRY["OvercookedV2-kitchen-menu1"]
        deadline = live.env.config["orders"]["time_limit"]
        first, second = _world("kitchen", "menu1"), _world("kitchen", "menu1")
        try:
            for world in (first, second):
                self.assertEqual(world.env.config["orders"]["time_limit"], 225)
                world.step([6, 6])
                self.assertEqual(int(world.extra("order_timer").max()), 225)
            self.assertEqual(live.env.config["orders"]["time_limit"], deadline)
            self.assertEqual(
                registered.keywords["config"]["orders"]["time_limit"], deadline
            )
        finally:
            for world in (first, second, live):
                world.env.close()


if __name__ == "__main__":
    unittest.main()
