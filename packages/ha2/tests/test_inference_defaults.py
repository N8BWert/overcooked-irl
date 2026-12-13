"""Regression coverage for sampled CLI defaults in both HA2 runners."""

import contextlib
import io
import unittest
from unittest.mock import patch

from ha2 import run, run_intent


class InferenceDefaultsTest(unittest.TestCase):
    def invoke(self, module, command="evaluate", options=()):
        with patch("sys.argv", ["ha2", command, *options]), patch.object(
            module, command
        ) as operation:
            module.main()
        operation.assert_called_once()
        return operation.call_args.args[0]

    def test_train_and_evaluate_default_to_sampling_both_policies(self):
        for module in (run, run_intent):
            for command in ("train", "evaluate"):
                with self.subTest(module=module.__name__, command=command):
                    args = self.invoke(module, command)
                    self.assertTrue(args.stochastic)
                    self.assertFalse(args.deterministic_worker)

    def test_existing_stochastic_option_remains_supported(self):
        for module in (run, run_intent):
            with self.subTest(module=module.__name__):
                self.assertTrue(self.invoke(module, options=["--stochastic"]).stochastic)

    def test_greedy_comparison_requires_explicit_override(self):
        for module in (run, run_intent):
            with self.subTest(module=module.__name__):
                args = self.invoke(module, options=["--deterministic-manager"])
                self.assertFalse(args.stochastic)
                self.assertFalse(args.deterministic_worker)

    def test_conflicting_manager_modes_are_rejected(self):
        for module in (run, run_intent):
            with self.subTest(module=module.__name__), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    self.invoke(module, options=["--stochastic", "--deterministic-manager"])
                self.assertEqual(error.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
