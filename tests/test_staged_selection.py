"""Verify that stage decisions use fixed-budget validation results only."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from run_staged import validation_selection


class StagedSelectionTests(unittest.TestCase):
    def write_run(self, root, name, seed, accuracy, loss, parameters=100, epochs=15):
        run = root / "runs" / f"{name}_seed{seed}"
        run.mkdir(parents=True)
        (run / "training_metrics.json").write_text(json.dumps({
            "config_id": name, "seed": seed, "epochs_trained": epochs,
            "final_val_accuracy": accuracy, "final_val_loss": loss,
            "non_embedding_params": parameters,
        }))
        return run

    def test_mean_validation_wins_without_reading_test_metrics(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for seed in [42, 43, 44]:
                first = self.write_run(root, "better_validation", seed, .8, .5)
                second = self.write_run(root, "better_test", seed, .7, .4)
                # Malformed test metrics would fail if selection tried to read
                # them. No test result is needed to choose a configuration.
                (first / "metrics.json").write_text("not valid JSON")
                (second / "metrics.json").write_text("not valid JSON")
            result = validation_selection(root, ["better_test", "better_validation"])
            self.assertEqual(result["selected_config_id"], "better_validation")
            self.assertFalse(result["test_used"])

    def test_accuracy_ties_use_loss_then_parameter_count(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for seed in [42, 43, 44]:
                self.write_run(root, "small", seed, .8, .5, 100)
                self.write_run(root, "large", seed, .8000000000000001, .5, 1000)
                self.write_run(root, "larger_loss", seed, .8, .6, 10)
            result = validation_selection(root, ["large", "larger_loss", "small"])
            self.assertEqual(result["selected_config_id"], "small")

    def test_incomplete_fixed_epoch_budget_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for seed in [42, 43, 44]:
                self.write_run(root, "short", seed, .9, .3, epochs=14)
            with self.assertRaisesRegex(ValueError, "exactly 15"):
                validation_selection(root, ["short"])


if __name__ == "__main__":
    unittest.main()
