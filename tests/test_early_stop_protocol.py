"""Validation-only stopping and embedding-LR selection checks."""

import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from run_early_stop import validation_decisions


class EarlyStopProtocolTests(unittest.TestCase):
    def write_run(self, root, config_id, seed, selected_accuracy, selected_loss=.4):
        directory = root / "runs" / f"{config_id}_seed{seed}"
        directory.mkdir(parents=True)
        (directory / "training_metrics.json").write_text(json.dumps({
            "training_complete": True, "config_id": config_id, "seed": seed,
            "epochs_trained": 15, "optimizer_steps": 1635, "save_every_epoch": True,
            "embedding_learning_rate": .001}))
        with (directory / "history.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["epoch", "val_loss", "val_accuracy"])
            writer.writeheader()
            for epoch in range(1, 16):
                writer.writerow({"epoch": epoch, "val_loss": selected_loss + abs(epoch - 2) * .1,
                                 "val_accuracy": selected_accuracy if epoch == 2 else .5})
                (directory / f"checkpoint_epoch_{epoch:02d}.pt").write_bytes(b"synthetic checkpoint presence marker")
        return directory

    def test_selects_from_validation_without_reading_test_scores(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for seed in (42, 43, 44):
                a = self.write_run(root, "better_accuracy", seed, .85, selected_loss=.5)
                b = self.write_run(root, "better_loss", seed, .8, selected_loss=.4)
                (a / "epoch_test_metrics.csv").write_text("do not parse test data")
                (b / "metrics.json").write_text("do not parse test data")
            selected = validation_decisions(root, ["better_loss", "better_accuracy"], [42, 43, 44])
            self.assertEqual(selected["selected_config_id"], "better_accuracy")
            self.assertFalse(selected["test_used"])
            self.assertTrue(all(row["selected_epoch"] == 2 and row["stop_epoch"] == 5
                                for row in selected["per_run"]))

    def test_missing_epoch_checkpoint_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            run = self.write_run(root, "missing", 42, .8)
            (run / "checkpoint_epoch_07.pt").unlink()
            with self.assertRaisesRegex(ValueError, "Missing epoch checkpoint"):
                validation_decisions(root, ["missing"], [42])


if __name__ == "__main__":
    unittest.main()
