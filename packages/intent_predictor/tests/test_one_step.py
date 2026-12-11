"""Regression checks for one-step targets and intent-vector consumers."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from ha2.build_intent_vector import (
    _next_step,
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
from intent_predictor.samples import LABEL_VERSION, MOTION_VERSION
from intent_predictor.train_intent import evaluate


class OneStepTests(unittest.TestCase):
    def test_network_and_partner_vector_use_one_direction_distribution(self):
        net = IntentNet()
        observations = torch.randn(2, OBSERVATION)
        task, motion = net(observations)
        self.assertEqual(HORIZON, 1)
        self.assertEqual(task.shape, (2, len(TASKS)))
        self.assertEqual(motion.shape, (2, 1, len(MOVES)))
        self.assertEqual(
            [suffix_width(k) for k in ("task", "motion", "both")], [17, 4, 21]
        )
        world = SimpleNamespace(manager_obs=lambda agent: observations[agent].numpy())
        expected = net.manager_suffix(observations, "both")
        result = build_intent_vector(world, intent=net)
        self.assertEqual(result.shape, (2, 21))
        np.testing.assert_allclose(result, expected[::-1])
        np.testing.assert_allclose(result[:, :17].sum(1), 1, atol=1e-6)
        np.testing.assert_allclose(result[:, 17:].sum(1), 1, atol=1e-6)

    def test_worker_direction_uses_current_observation_without_a_rollout(self):
        # No environment/step interface is provided: future simulation must not occur.
        world = SimpleNamespace(worker_obs=lambda agent, task: np.array([agent, task]))
        full = np.array([[0.1, 0.2, 0.3, 0.2, 0.2, 0, 0], [0, 0, 0, 0, 1, 0, 0]])
        with patch(
            "ha2.build_intent_vector._worker_probs", return_value=full
        ) as worker:
            result = _next_step(world, object(), np.array([3, 4]))
        np.testing.assert_array_equal(worker.call_args.args[1], [[0, 3], [1, 4]])
        np.testing.assert_allclose(result, [[0.125, 0.25, 0.375, 0.25], [0.25] * 4])
        worker.assert_called_once()

    def test_evaluation_rejects_broadcastable_target_horizon_mismatch(self):
        data = {
            "obs": np.zeros((2, OBSERVATION), dtype=np.float32),
            "task": np.array([0, 1]),
            "motion": np.zeros((2, 5), dtype=np.int64),
        }
        with self.assertRaisesRegex(ValueError, "horizons differ"):
            evaluate(IntentNet(), data)

    def test_nonmovement_has_no_direction_score(self):
        data = {
            "obs": np.zeros((2, OBSERVATION), dtype=np.float32),
            "task": np.array([0, 1]),
            "motion": np.full((2, 1), -1, dtype=np.int64),
        }
        scores, _, _ = evaluate(IntentNet(), data)
        self.assertEqual(scores["motion_support"], 0)
        self.assertIsNone(scores["motion_accuracy"])
        self.assertEqual(scores["motion_accuracy_by_offset"], [None])

    def test_saved_one_step_model_round_trip_for_consumer(self):
        net = IntentNet()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "intent.pt"
            torch.save(
                {
                    "state_dict": net.state_dict(),
                    "horizon": 1,
                    "tasks": TASKS,
                    "label_version": LABEL_VERSION,
                    "motion_version": MOTION_VERSION,
                    "observation_version": OBSERVATION_VERSION,
                },
                path,
            )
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
            torch.save(
                {
                    "horizon": 1,
                    "moves": MOVES,
                    "tasks": TASKS,
                    "label_version": LABEL_VERSION,
                    "motion_version": MOTION_VERSION,
                    "state_dict": {},
                },
                path,
            )
            with self.assertRaisesRegex(ValueError, "observation definition"):
                open_task_models({"intent_source": "intent", "intent_path": path})
            with (
                patch("sys.argv", ["evaluate", "--experiment", str(root)]),
                self.assertRaisesRegex(ValueError, "observation definition"),
            ):
                evaluate_checkpoint()

    def test_old_checkpoint_is_rejected_by_evaluation_and_consumer(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "seed_0").mkdir()
            path = root / "seed_0" / "intent.pt"
            torch.save({"horizon": 5, "state_dict": {}}, path)
            with self.assertRaisesRegex(ValueError, "one-step"):
                open_task_models({"intent_source": "intent", "intent_path": path})
            with (
                patch("sys.argv", ["evaluate", "--experiment", str(root)]),
                self.assertRaisesRegex(ValueError, "one-step"),
            ):
                evaluate_checkpoint()


if __name__ == "__main__":
    unittest.main()
