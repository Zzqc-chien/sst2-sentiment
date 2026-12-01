"""Validation-only scheduler selection and exact fixed-LR baseline checks."""

import csv
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from run_scheduler import FIXED, RULE, SCHEMES, SCHEDULE, compare_previous_baseline, validation_decisions


class SchedulerProtocolTests(unittest.TestCase):
    seeds = [42, 43, 44]

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.output, self.previous = self.root / "new", self.root / "previous"
        for name, scheduler in {"fixed_lr": "none", "warmup_cosine": "warmup_cosine"}.items():
            for seed in self.seeds:
                directory = self.directory(name, seed)
                directory.mkdir(parents=True)
                config = {**FIXED, **SCHEDULE, "config_id": name, "seed": seed,
                          "lr_scheduler": scheduler, "learning_rate": .001,
                          "max_epochs": 15, "early_stopping": False, "primary_endpoint": "final_epoch"}
                metrics = {"config_id": name, "seed": seed, "training_complete": True,
                           "epochs_trained": 15, "optimizer_steps": 1635, "save_every_epoch": True,
                           "initial_embedding_sha256": f"embedding-{seed}",
                           "initial_encoder_sha256": f"encoder-{seed}",
                           "initial_classifier_sha256": f"classifier-{seed}"}
                (directory / "config.json").write_text(json.dumps(config))
                (directory / "training_metrics.json").write_text(json.dumps(metrics))
                self.history(directory)
                for epoch in range(1, 16):
                    (directory / f"checkpoint_epoch_{epoch:02d}.pt").write_bytes(b"presence marker")

    def directory(self, name, seed):
        return self.output / "runs" / f"{name}_seed{seed}"

    @staticmethod
    def history(directory, accuracy=.8, loss=.4, future_nan=False):
        with (directory / "history.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["epoch", "train_loss", "val_loss", "val_accuracy", "epoch_seconds"])
            writer.writeheader()
            for epoch in range(1, 16):
                writer.writerow({"epoch": epoch, "train_loss": 1 / epoch,
                                 "val_loss": loss + abs(epoch - 2) * .1 if epoch <= 5 else float("nan") if future_nan else .001,
                                 "val_accuracy": accuracy if epoch == 2 else .5 if epoch <= 5 else float("nan") if future_nan else 1,
                                 "epoch_seconds": epoch * .01})

    @staticmethod
    def update(path, **changes):
        path.write_text(json.dumps({**json.loads(path.read_text()), **changes}))

    def select(self):
        return validation_decisions(self.output, self.seeds)

    def test_registry_preserves_architecture_and_declares_exact_schedule_horizon(self):
        self.assertEqual(SCHEMES, {"fixed_lr": "none", "warmup_cosine": "warmup_cosine"})
        self.assertEqual(SCHEDULE, {"warmup_ratio": .03, "min_lr_ratio": .01})
        self.assertEqual(math.ceil(SCHEDULE["warmup_ratio"] * 1635), 50)
        self.assertEqual((FIXED["hidden_size"], FIXED["num_layers"], FIXED["fc_layers"]), (128, 1, 1))
        self.assertEqual(FIXED["pooling"], "last")
        self.assertEqual(FIXED["embedding_learning_rate"], .0003)
        self.assertAlmostEqual(.001 * SCHEDULE["min_lr_ratio"], 1e-5)
        self.assertAlmostEqual(.0003 * SCHEDULE["min_lr_ratio"], 3e-6)
        self.assertEqual(RULE, {"monitor": "val_loss", "patience": 3, "min_delta": 0.0, "restore_best": True})

    def test_selection_averages_seeds_ignores_test_files_and_uses_only_stopping_prefix(self):
        for seed, accuracy in zip(self.seeds, [.7, .85, 1]):
            self.history(self.directory("warmup_cosine", seed), accuracy=accuracy, future_nan=True)
        for directory in (self.output / "runs").iterdir():
            for filename in ("metrics.json", "epoch_test_metrics.csv", "epoch_predictions.csv"):
                (directory / filename).write_text("DO NOT PARSE TEST SCORES")
        result = self.select()
        self.assertFalse(result["test_used"])
        self.assertEqual(result["selected_config_id"], "warmup_cosine")
        self.assertAlmostEqual(result["ranking"][0]["selected_val_accuracy_mean"], .85)
        self.assertEqual(len(result["per_run"]), 6)
        self.assertTrue(all(row["n_runs"] == 3 for row in result["ranking"]))
        for row in result["per_run"]:
            self.assertEqual(row["selected_epoch"], 2)
            self.assertEqual(row["stop_epoch"], 5)
            self.assertEqual(row["lr_scheduler"], SCHEMES[row["config_id"]])

    def test_tied_accuracy_uses_bce_then_configuration_identity(self):
        self.assertEqual(self.select()["selected_config_id"], "fixed_lr")
        for seed in self.seeds:
            self.history(self.directory("warmup_cosine", seed), accuracy=.8000000000000001, loss=.3)
        self.assertEqual(self.select()["selected_config_id"], "warmup_cosine")

    def test_scheduler_fixed_settings_and_identity_mismatches_are_rejected(self):
        directory = self.directory("warmup_cosine", 42)
        paths = [directory / "config.json", directory / "training_metrics.json"]
        originals = {path: path.read_bytes() for path in paths}
        mutations = [(paths[0], changes) for changes in
                     ({"warmup_ratio": .1}, {"min_lr_ratio": .1}, {"lr_scheduler": "none"},
                      {"learning_rate": .0003}, {"embedding_learning_rate": .0001},
                      {"hidden_size": 64}, {"num_layers": 2}, {"fc_layers": 2},
                      {"pooling": "mean"}, {"max_epochs": 14}, {"early_stopping": True},
                      {"primary_endpoint": "best_checkpoint"}, {"config_id": "fixed_lr"}, {"seed": 43})]
        mutations += [(paths[1], {"config_id": "fixed_lr"}), (paths[1], {"seed": 43})]
        for path, changes in mutations:
            with self.subTest(path=path.name, changes=changes):
                for original_path, values in originals.items():
                    original_path.write_bytes(values)
                self.update(path, **changes)
                with self.assertRaisesRegex(ValueError, "Mismatched run identity|Unexpected fixed or scheduler"):
                    self.select()

    def test_complete_training_and_all_fifteen_checkpoints_are_required(self):
        directory = self.directory("fixed_lr", 42)
        path = directory / "training_metrics.json"
        original = path.read_bytes()
        for changes in ({"training_complete": False}, {"epochs_trained": 14},
                        {"optimizer_steps": 1634}, {"save_every_epoch": False}):
            with self.subTest(changes=changes):
                path.write_bytes(original)
                self.update(path, **changes)
                with self.assertRaisesRegex(ValueError, "Incomplete checkpoint trajectory"):
                    self.select()
        path.write_bytes(original)
        (directory / "checkpoint_epoch_12.pt").unlink()
        with self.assertRaisesRegex(ValueError, "Missing epoch checkpoint"):
            self.select()

    def test_history_must_contain_fifteen_epochs_in_order_even_after_stop(self):
        path = self.directory("fixed_lr", 42) / "history.csv"
        lines = path.read_text().splitlines()
        for invalid in (lines[:-1], [*lines[:7], lines[8], lines[7], *lines[9:]]):
            with self.subTest(rows=len(invalid)):
                path.write_text("\n".join(invalid) + "\n")
                with self.assertRaisesRegex(ValueError, "15 ordered history"):
                    self.select()

    def baseline_pair(self, num_layers=1, fc_layers=1):
        for seed in self.seeds:
            current = self.directory("fixed_lr", seed)
            prior = self.previous / "runs" / f"lstm{num_layers}_fc{fc_layers}_seed{seed}"
            prior.mkdir(parents=True)
            (prior / "training_metrics.json").write_bytes((current / "training_metrics.json").read_bytes())
            self.history(prior)
            # Timing differs while the optimization trajectory stays identical.
            path = prior / "history.csv"
            with path.open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            for row in rows:
                row["epoch_seconds"] = 100
            with path.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            for directory in (current, prior):
                torch.save({"state_dict": {"encoder.weight": torch.tensor([.2, -.4]),
                                           "classifier.bias": torch.tensor([.1])}}, directory / "checkpoint_final.pt")

    def test_fixed_lr_baseline_reproduction_allows_only_timing_differences(self):
        self.baseline_pair()
        result = compare_previous_baseline(self.output, self.previous, self.seeds)
        self.assertTrue(result["all_exactly_reproduced"])
        self.assertEqual(len(result["per_seed"]), 3)
        self.assertTrue(all(row["matching_initial_hashes"] and row["identical_non_timing_history"]
                            and row["identical_final_state_dict"] for row in result["per_seed"]))

    def test_two_layer_selection_requires_the_explicit_matching_architecture(self):
        for directory in (self.output / "runs").iterdir():
            self.update(directory / "config.json", num_layers=2, fc_layers=2)
        result = validation_decisions(self.output, self.seeds, num_layers=2, fc_layers=2)
        self.assertFalse(result["test_used"])
        self.assertEqual(len(result["per_run"]), 6)
        self.assertEqual(result["selected_config_id"], "fixed_lr")
        self.assertTrue(all(row["num_layers"] == 2 and row["fc_layers"] == 2
                            for row in result["per_run"]))
        # The unchanged default continues to require the original shallow model.
        with self.assertRaisesRegex(ValueError, "Unexpected fixed or scheduler settings"):
            self.select()
        self.update(self.directory("warmup_cosine", 42) / "config.json", fc_layers=1)
        with self.assertRaisesRegex(ValueError, "Unexpected fixed or scheduler settings"):
            validation_decisions(self.output, self.seeds, num_layers=2, fc_layers=2)

    def test_two_layer_baseline_uses_the_original_lstm2_fc2_paths(self):
        self.baseline_pair(num_layers=2, fc_layers=2)
        self.assertFalse((self.previous / "runs" / "lstm1_fc1_seed42").exists())
        result = compare_previous_baseline(self.output, self.previous, self.seeds,
                                           num_layers=2, fc_layers=2)
        self.assertTrue(result["all_exactly_reproduced"])
        self.assertEqual([Path(row["previous_run_path"]).name for row in result["per_seed"]],
                         [f"lstm2_fc2_seed{seed}" for seed in self.seeds])

    def test_baseline_initialization_trajectory_or_final_weights_cannot_change(self):
        self.baseline_pair()
        current = self.directory("fixed_lr", 42)
        paths = [current / name for name in ("training_metrics.json", "history.csv", "checkpoint_final.pt")]
        originals = {path: path.read_bytes() for path in paths}
        for field in ("initialization", "history", "weights"):
            with self.subTest(field=field):
                for path, values in originals.items():
                    path.write_bytes(values)
                if field == "initialization":
                    self.update(paths[0], initial_embedding_sha256="changed")
                elif field == "history":
                    paths[1].write_text(paths[1].read_text().replace("1.0", "0.123", 1))
                else:
                    torch.save({"state_dict": {"encoder.weight": torch.tensor([.2, -.3]),
                                               "classifier.bias": torch.tensor([.1])}}, paths[2])
                with self.assertRaisesRegex(RuntimeError, "fixed-LR baseline differs"):
                    compare_previous_baseline(self.output, self.previous, self.seeds)


if __name__ == "__main__":
    unittest.main()
