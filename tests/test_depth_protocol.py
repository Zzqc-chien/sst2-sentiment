"""Factorial-depth identity, validation-only stopping and reproduction checks."""

import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from run_depth import DEPTHS, FIXED, RULE, compare_previous_baseline, validation_decisions


DEPTH_REGISTRY = {"lstm1_fc1": (1, 1), "lstm2_fc1": (2, 1),
                  "lstm1_fc2": (1, 2), "lstm2_fc2": (2, 2)}
PARAMETERS = {"lstm1_fc1": 220289, "lstm2_fc1": 352385,
              "lstm1_fc2": 236801, "lstm2_fc2": 368897}


class DepthProtocolTests(unittest.TestCase):
    seeds = [42, 43, 44]

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.output, self.previous = self.root / "new", self.root / "previous"
        for name, (layers, fc) in DEPTH_REGISTRY.items():
            for seed in self.seeds:
                directory = self.directory(name, seed)
                directory.mkdir(parents=True)
                config = {**FIXED, "config_id": name, "seed": seed, "num_layers": layers,
                          "fc_layers": fc, "learning_rate": .001, "max_epochs": 15,
                          "early_stopping": False, "primary_endpoint": "final_epoch"}
                metrics = {"training_complete": True, "config_id": name, "seed": seed,
                           "epochs_trained": 15, "optimizer_steps": 1635, "save_every_epoch": True,
                           "non_embedding_params": PARAMETERS[name], "total_params": PARAMETERS[name] + 2142600,
                           "initial_embedding_sha256": f"embedding-{seed}",
                           "initial_encoder_sha256": f"encoder-{layers}-{seed}",
                           "initial_classifier_sha256": f"classifier-{layers}-{fc}-{seed}"}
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
        return validation_decisions(self.output, self.seeds, patience=3)

    def test_complete_two_by_two_registry_and_parameter_ties(self):
        self.assertEqual(DEPTHS, DEPTH_REGISTRY)
        self.assertEqual(set(DEPTHS.values()), {(1, 1), (1, 2), (2, 1), (2, 2)})
        self.assertEqual(RULE, {"monitor": "val_loss", "patience": 3, "min_delta": 0.0, "restore_best": True})
        selected = self.select()
        self.assertEqual(selected["selected_config_id"], "lstm1_fc1")
        self.assertEqual(len(selected["per_run"]), 12)
        self.assertEqual({r["config_id"]: r["non_embedding_params"] for r in selected["ranking"]}, PARAMETERS)
        for row in selected["per_run"]:
            self.assertEqual((row["num_layers"], row["fc_layers"]), DEPTH_REGISTRY[row["config_id"]])

    def test_seed_averages_use_no_test_data_and_no_poststop_validation_values(self):
        for seed, accuracy in zip(self.seeds, [.7, .85, 1]):
            self.history(self.directory("lstm1_fc2", seed), accuracy=accuracy, future_nan=True)
        for directory in (self.output / "runs").iterdir():
            for filename in ("metrics.json", "epoch_test_metrics.csv", "epoch_predictions.csv"):
                (directory / filename).write_text("DO NOT PARSE TEST SCORES")
        selected = self.select()
        self.assertFalse(selected["test_used"])
        self.assertEqual(selected["selected_config_id"], "lstm1_fc2")
        self.assertAlmostEqual(selected["ranking"][0]["selected_val_accuracy_mean"], .85)
        self.assertTrue(all(row["n_runs"] == 3 for row in selected["ranking"]))
        self.assertTrue(all(r["selected_epoch"] == 2 and r["stop_epoch"] == 5 for r in selected["per_run"]))

    def test_ranking_uses_accuracy_before_bce_before_parameter_count(self):
        for seed in self.seeds:
            self.history(self.directory("lstm2_fc2", seed), accuracy=.81, loss=.7)
        self.assertEqual(self.select()["selected_config_id"], "lstm2_fc2")
        for seed in self.seeds:
            self.history(self.directory("lstm2_fc2", seed), accuracy=.8, loss=.4)
            self.history(self.directory("lstm1_fc1", seed), accuracy=.8, loss=.5)
        self.assertEqual(self.select()["selected_config_id"], "lstm1_fc2")

    def test_incomplete_training_budget_and_missing_checkpoint_are_rejected(self):
        directory = self.directory("lstm1_fc1", 42)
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

    def test_layer_and_run_identity_mismatches_are_rejected(self):
        directory = self.directory("lstm2_fc2", 42)
        paths = [directory / "config.json", directory / "training_metrics.json"]
        originals = {path: path.read_bytes() for path in paths}
        for path, changes in ((paths[0], {"num_layers": 1}), (paths[0], {"fc_layers": 1}),
                              (paths[0], {"config_id": "lstm1_fc1"}), (paths[0], {"seed": 43}),
                              (paths[1], {"config_id": "lstm1_fc1"}), (paths[1], {"seed": 43})):
            with self.subTest(path=path.name, changes=changes):
                for p, data in originals.items():
                    p.write_bytes(data)
                self.update(path, **changes)
                with self.assertRaisesRegex(ValueError, "Mismatched run identity or layer"):
                    self.select()

    def test_fixed_settings_and_stopping_policy_cannot_drift(self):
        path = self.directory("lstm2_fc2", 42) / "config.json"
        original = path.read_bytes()
        for changes in ({"hidden_size": 64}, {"dropout": .2}, {"pooling": "mean"},
                        {"embedding_learning_rate": .0001}, {"learning_rate": .0003},
                        {"max_epochs": 14}, {"early_stopping": True}, {"primary_endpoint": "best_checkpoint"}):
            with self.subTest(changes=changes):
                path.write_bytes(original)
                self.update(path, **changes)
                with self.assertRaisesRegex(ValueError, "Unexpected fixed settings"):
                    self.select()
        with self.assertRaisesRegex(ValueError, "patience=3"):
            validation_decisions(self.output, self.seeds, patience=2)

    def test_all_fifteen_history_epochs_must_remain_ordered(self):
        path = self.directory("lstm1_fc1", 42) / "history.csv"
        lines = path.read_text().splitlines()
        for invalid in (lines[:-1], [*lines[:7], lines[8], lines[7], *lines[9:]]):
            with self.subTest(rows=len(invalid)):
                path.write_text("\n".join(invalid) + "\n")
                with self.assertRaisesRegex(ValueError, "15 ordered history"):
                    self.select()

    def test_parameter_counts_must_match_across_seeds(self):
        self.update(self.directory("lstm2_fc1", 43) / "training_metrics.json", total_params=1)
        with self.assertRaisesRegex(ValueError, "Parameter counts differ"):
            self.select()

    def baseline_pair(self):
        for seed in self.seeds:
            current = self.directory("lstm1_fc1", seed)
            previous = self.previous / "runs" / f"emb_lr_3e-4_seed{seed}"
            previous.mkdir(parents=True)
            (previous / "training_metrics.json").write_bytes((current / "training_metrics.json").read_bytes())
            with (current / "history.csv").open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            for row in rows:
                row["epoch_seconds"] = 100
            with (previous / "history.csv").open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            for directory in (current, previous):
                torch.save({"state_dict": {"encoder.weight": torch.tensor([.2, -.4]),
                                           "classifier.bias": torch.tensor([.1])}}, directory / "checkpoint_final.pt")

    def test_baseline_reproduction_allows_only_timing_differences(self):
        self.baseline_pair()
        result = compare_previous_baseline(self.output, self.previous, self.seeds)
        self.assertTrue(result["all_exactly_reproduced"])
        self.assertEqual(len(result["per_seed"]), 3)
        self.assertTrue(all(r["matching_initial_hashes"] and r["identical_non_timing_history"]
                            and r["identical_final_state_dict"] for r in result["per_seed"]))

    def test_changed_baseline_initialization_history_or_weights_are_rejected(self):
        self.baseline_pair()
        current = self.directory("lstm1_fc1", 42)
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
                with self.assertRaisesRegex(RuntimeError, "baseline differs"):
                    compare_previous_baseline(self.output, self.previous, self.seeds)


if __name__ == "__main__":
    unittest.main()
