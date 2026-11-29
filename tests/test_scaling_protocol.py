"""Selection checks for the larger-embedding and LSTM-width study."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from run_scaling import select_by_validation


class ScalingProtocolTests(unittest.TestCase):
    def write_run(self, root, name, seed, accuracy, loss, parameters=100, epochs=15):
        directory = root / "runs" / f"{name}_seed{seed}"
        directory.mkdir(parents=True)
        (directory / "training_metrics.json").write_text(json.dumps({
            "training_complete": True, "config_id": name, "seed": seed,
            "epochs_trained": epochs, "optimizer_steps": 109 * epochs,
            "primary_endpoint": "final_epoch", "final_val_accuracy": accuracy,
            "final_val_loss": loss, "non_embedding_params": parameters,
            "total_params": parameters + 1000}))
        return directory

    def test_selection_reads_training_metrics_only_and_averages_all_seeds(self):
        seeds = [42, 43, 44]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for seed, accuracy in zip(seeds, [.7, .8, .9]):
                first = self.write_run(root, "better_validation", seed, accuracy, .5)
                second = self.write_run(root, "better_test", seed, .79, .4)
                for directory in (first, second):
                    (directory / "metrics.json").write_text("Do not parse test metrics")
            selection = select_by_validation(root, ["better_test", "better_validation"], seeds)
            self.assertEqual(selection["selected_config_id"], "better_validation")
            self.assertAlmostEqual(selection["ranking"][0]["final_val_accuracy_mean"], .8)
            self.assertFalse(selection["test_used"])

    def test_ties_use_loss_then_parameter_count(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for seed in (42, 43, 44):
                self.write_run(root, "small", seed, .8, .5, 100)
                self.write_run(root, "large", seed, .8000000000000001, .5, 1000)
                self.write_run(root, "higher_loss", seed, .8, .6, 50)
            selection = select_by_validation(root, ["large", "higher_loss", "small"], [42, 43, 44])
            self.assertEqual(selection["selected_config_id"], "small")

    def test_incomplete_budget_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.write_run(root, "short", 42, .99, .1, epochs=14)
            with self.assertRaisesRegex(ValueError, "Incomplete 15-epoch"):
                select_by_validation(root, ["short"], [42])


if __name__ == "__main__":
    unittest.main()
