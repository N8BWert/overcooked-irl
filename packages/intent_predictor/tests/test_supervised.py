"""Regression tests for data leakage, target semantics, and reported metrics."""

import unittest
from copy import deepcopy

import numpy as np
from intent_predictor.artifacts import text_sha256
from intent_predictor.protocol import classification, make_split, partition
from intent_predictor.samples import _moves, _task_labels, validate_episode
from intent_predictor.train_intent import class_weights, parse_args


def example_people(count=10):
    return [
        {
            "source_file": f"gameplay-{i:02d}.json",
            "source_sha256": f"source-{i}",
            "episode_id": f"gameplay-{i:02d}.json:0",
            "episode_sha256": f"episode-{i}",
            "layout": "kitchen",
            "menu": "menu1",
            "seed": i,
            "agent": agent,
            "obs": np.zeros((4, 254), dtype=np.float32),
        }
        for i in range(count)
        for agent in (0, 1)
    ]


class ArtifactTests(unittest.TestCase):
    def test_git_line_endings_preserve_text_hash(self):
        linux = b'{\n  "seed": 42\n}\n'
        windows = linux.replace(b"\n", b"\r\n")
        self.assertEqual(text_sha256(linux), text_sha256(windows))
        self.assertNotEqual(
            text_sha256(linux), text_sha256(linux.replace(b"42", b"43"))
        )


class SplitTests(unittest.TestCase):
    def test_session_split_is_disjoint_and_repeatable(self):
        people = example_people()
        manifest = make_split(people, seed=42)
        self.assertEqual(manifest, make_split(people, seed=42))
        groups = partition(people, manifest)
        self.assertEqual(
            [len(groups[key]) for key in ("train", "validation", "test")], [12, 4, 4]
        )
        files = [{p["source_file"] for p in group} for group in groups.values()]
        self.assertFalse(
            files[0] & files[1] or files[0] & files[2] or files[1] & files[2]
        )

    def test_multiple_episodes_and_shared_seed_stay_together(self):
        people = example_people()
        for p in people[2:4]:
            p["seed"] = 0
        extra = deepcopy(people[0])
        extra.update(episode_id="gameplay-00.json:1", episode_sha256="extra", seed=99)
        people.append(extra)
        groups = partition(people, make_split(people))
        locations = {
            p["episode_id"]: split for split, members in groups.items() for p in members
        }
        self.assertEqual(
            locations["gameplay-00.json:0"], locations["gameplay-01.json:0"]
        )
        self.assertEqual(
            locations["gameplay-00.json:0"], locations["gameplay-00.json:1"]
        )

    def test_changed_source_invalidates_saved_split(self):
        people = example_people()
        manifest = make_split(people)
        people[0]["source_sha256"] = "changed"
        with self.assertRaisesRegex(ValueError, "Dataset differs"):
            partition(people, manifest)

    def test_split_manifest_records_the_input_definition(self):
        people = example_people()
        manifest = make_split(people)
        manifest.pop("observation_version")
        with self.assertRaisesRegex(ValueError, "Observation definition"):
            partition(people, manifest)

    def test_manually_split_coplayers_are_rejected(self):
        people = example_people()
        manifest = make_split(people)
        old = manifest["members"][0]["split"]
        manifest["members"][0]["split"] = "test" if old != "test" else "train"
        with self.assertRaisesRegex(ValueError, "crosses"):
            partition(people, manifest)


class LabelTests(unittest.TestCase):
    def test_motion_preserves_time_and_masks_nonmovement(self):
        self.assertEqual(_moves([0, 6, 4, 2, 3, 1], 0), [0, -1, -1, 2, 3])
        self.assertEqual(_moves([0, 6, 4, 2, 3, 1], 1), [-1, -1, 2, 3, 1])
        self.assertEqual(_moves([0, 6, 4, 2, 3, 1], 2), [-1, 2, 3, 1, -1])
        self.assertEqual(_moves([0, 6, 4, 2, 3, 1], 4), [3, 1, -1, -1, -1])
        self.assertEqual(_moves([0, 6, 4, 2, 3, 1], 6), [-1] * 5)

    def test_successful_events_and_unresolved_tail(self):
        target, deadline = _task_labels(6, [(1, 5), (3, 6)])
        np.testing.assert_array_equal(target, [5, 5, 6, 6, -1, -1])
        np.testing.assert_array_equal(deadline, [1, 1, 3, 3, -1, -1])
        np.testing.assert_array_equal(_task_labels(3, [])[0], [-1, -1, -1])

    def test_unequal_lengths_do_not_silently_truncate(self):
        frame = {"position": [1, 2], "action": 0}
        episode = {
            "seed": 0,
            "layout": "kitchen",
            "menu": "menu1",
            "p1": [frame],
            "p2": [frame, frame],
        }
        with self.assertRaisesRegex(ValueError, "equal lengths"):
            validate_episode(episode)

    def test_invalid_actions_are_rejected(self):
        frame = {"position": [1, 2], "action": 7}
        episode = {
            "seed": 0,
            "layout": "kitchen",
            "menu": "menu1",
            "p1": [frame],
            "p2": [frame],
        }
        with self.assertRaisesRegex(ValueError, "Invalid action"):
            validate_episode(episode)


class MetricTests(unittest.TestCase):
    def test_unknown_and_unsupported_classes_are_explicit(self):
        scores = classification(
            np.array([0, 0, 1, -1]), np.array([0, 1, 1, 2]), ("a", "b", "c")
        )
        self.assertEqual(scores["support"], 3)
        self.assertEqual(scores["excluded_unknown"], 1)
        self.assertAlmostEqual(scores["accuracy"], 2 / 3)
        self.assertAlmostEqual(scores["macro_f1"], 2 / 3)
        self.assertAlmostEqual(scores["macro_f1_all_classes"], 4 / 9)
        self.assertEqual(scores["macro_labels"], ["a", "b"])
        self.assertEqual(scores["confusion_matrix"], [[1, 1, 0], [0, 1, 0], [0, 0, 0]])

    def test_class_weights_ignore_unknown_targets(self):
        a = class_weights(np.array([0, 0, 1]))
        b = class_weights(np.array([0, 0, 1, -1, -1]))
        np.testing.assert_array_equal(a, b)
        self.assertGreater(a[1], a[0])
        self.assertEqual(a[2], 0)

    def test_previous_missing_cli_options_are_available(self):
        args = parse_args(["--trunk", "small", "--patience", "3"])
        self.assertEqual((args.trunk, args.patience), ("small", 3))


if __name__ == "__main__":
    unittest.main()
