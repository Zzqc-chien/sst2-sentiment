"""Validation-only width selection and external hidden-128 reuse checks."""

import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from run_small_hidden import WIDTHS, run_paths, validation_decisions


class SmallHiddenProtocolTests(unittest.TestCase):
    seeds = [42, 43, 44]

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.output = self.root / "new_widths"
        self.control = self.root / "existing_lr_study"

    def write_run(self, config_id, seed, selected_accuracy=.8, selected_loss=.4,
                  parameters=None):
        hidden = WIDTHS[config_id]
        source_id = "emb_lr_3e-4" if hidden == 128 else config_id
        directory = run_paths(self.output, self.control, [seed])[config_id, seed]
        directory.mkdir(parents=True)
        parameters = parameters if parameters is not None else 4 * hidden * (300 + hidden + 2) + hidden + 1
        config = {"config_id": source_id, "seed": seed, "kind": "lstm", "hidden_size": hidden,
                  "embedding_dim": 300, "pooling": "last", "dropout": .5,
                  "embedding_learning_rate": .0003, "learning_rate": .001,
                  "save_every_epoch": True, "max_epochs": 15, "early_stopping": False}
        metrics = {"training_complete": True, "config_id": source_id, "seed": seed,
                   "hidden_size": hidden, "epochs_trained": 15, "optimizer_steps": 1635,
                   "save_every_epoch": True, "embedding_learning_rate": .0003,
                   "non_embedding_params": parameters, "total_params": 2142600 + parameters}
        (directory / "config.json").write_text(json.dumps(config))
        (directory / "training_metrics.json").write_text(json.dumps(metrics))
        with (directory / "history.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["epoch", "train_loss", "val_loss", "val_accuracy"])
            writer.writeheader()
            for epoch in range(1, 16):
                # The policy selects epoch 2 and stops at epoch 5. Epoch 6 has
                # spectacular later validation scores that must remain unused.
                loss = selected_loss + abs(epoch - 2) * .1 if epoch <= 5 else .001
                accuracy = selected_accuracy if epoch == 2 else .5 if epoch <= 5 else 1
                writer.writerow({"epoch": epoch, "train_loss": 1 / epoch,
                                 "val_loss": loss, "val_accuracy": accuracy})
                (directory / f"checkpoint_epoch_{epoch:02d}.pt").write_bytes(b"synthetic presence marker")
        return directory

    def write_study(self, specifications=None):
        specifications = specifications or {}
        for config_id in WIDTHS:
            specification = specifications.get(config_id, {})
            for index, seed in enumerate(self.seeds):
                accuracy = specification.get("accuracies", [.8] * 3)[index]
                self.write_run(config_id, seed, selected_accuracy=accuracy,
                               selected_loss=specification.get("loss", .4),
                               parameters=specification.get("parameters"))

    def select(self):
        return validation_decisions(self.output, self.control, self.seeds, patience=3)

    @staticmethod
    def update_json(path, **updates):
        values = json.loads(path.read_text())
        path.write_text(json.dumps({**values, **updates}))

    def test_run_paths_reference_original_hidden128_controls_without_aliasing_files(self):
        paths = run_paths(self.output, self.control, self.seeds)
        self.assertEqual(len(paths), 9)
        for seed in self.seeds:
            self.assertEqual(paths["hidden128", seed],
                             self.control / "runs" / f"emb_lr_3e-4_seed{seed}")
            for config_id in ("hidden32", "hidden64"):
                self.assertEqual(paths[config_id, seed], self.output / "runs" / f"{config_id}_seed{seed}")

    def test_selection_averages_seeds_and_never_reads_test_scores_or_future_epochs(self):
        self.write_study({"hidden32": {"accuracies": [.7, .8, .9]},
                          "hidden64": {"accuracies": [.79] * 3},
                          "hidden128": {"accuracies": [.78] * 3}})
        for directory in run_paths(self.output, self.control, self.seeds).values():
            (directory / "metrics.json").write_text("DO NOT PARSE TEST SCORES")
            (directory / "epoch_test_metrics.csv").write_text("DO NOT PARSE TEST TRAJECTORIES")
            (directory / "epoch_predictions.csv").write_text("DO NOT PARSE TEST LABELS")
        result = self.select()
        self.assertFalse(result["test_used"])
        self.assertEqual(result["selected_config_id"], "hidden32")
        self.assertAlmostEqual(result["ranking"][0]["selected_val_accuracy_mean"], .8)
        self.assertEqual(result["ranking"][0]["n_runs"], 3)
        self.assertEqual(result["rule"], {"monitor": "val_loss", "patience": 3,
                                          "min_delta": 0.0, "restore_best": True})
        self.assertTrue(all(row["selected_epoch"] == 2 and row["stop_epoch"] == 5
                            for row in result["per_run"]))

    def test_comparison_alias_preserves_external_control_identity_and_contents(self):
        self.write_study()
        control_paths = [run_paths(self.output, self.control, self.seeds)["hidden128", seed]
                         for seed in self.seeds]
        before = {path: path.read_bytes() for directory in control_paths
                  for path in directory.iterdir() if path.is_file()}
        result = self.select()
        controls = [row for row in result["per_run"] if row["config_id"] == "hidden128"]
        self.assertEqual(len(controls), 3)
        for row in controls:
            self.assertEqual(row["source_config_id"], "emb_lr_3e-4")
            self.assertEqual(row["hidden_size"], 128)
            self.assertEqual(row["embedding_learning_rate"], .0003)
            self.assertTrue(row["reused_control"])
            self.assertEqual(Path(row["run_path"]),
                             (self.control / "runs" / f"emb_lr_3e-4_seed{row['seed']}").resolve())
        self.assertTrue(all(not row["reused_control"] for row in result["per_run"]
                            if row["config_id"] != "hidden128"))
        self.assertEqual(before, {path: path.read_bytes() for path in before})
        self.assertFalse((self.output / "runs" / "hidden128_seed42").exists())

    def test_higher_accuracy_wins_before_lower_bce_or_smaller_size(self):
        self.write_study({"hidden32": {"accuracies": [.8] * 3, "loss": .3},
                          "hidden64": {"accuracies": [.79] * 3, "loss": .2},
                          "hidden128": {"accuracies": [.81] * 3, "loss": .7}})
        self.assertEqual(self.select()["selected_config_id"], "hidden128")

    def test_accuracy_ties_use_bce_before_parameter_count(self):
        self.write_study({"hidden32": {"loss": .5}, "hidden64": {"loss": .4},
                          "hidden128": {"loss": .4}})
        self.assertEqual(self.select()["selected_config_id"], "hidden64")

    def test_accuracy_and_bce_ties_use_fewer_nonembedding_parameters(self):
        self.write_study({"hidden32": {"accuracies": [.8] * 3},
                          "hidden64": {"accuracies": [.8000000000000001] * 3},
                          "hidden128": {"accuracies": [.8] * 3}})
        result = self.select()
        self.assertEqual(result["selected_config_id"], "hidden32")
        self.assertEqual([row["non_embedding_params"] for row in result["ranking"]],
                         [42785, 93761, 220289])

    def test_incomplete_budget_save_policy_or_checkpoint_series_is_rejected(self):
        self.write_study()
        directory = run_paths(self.output, self.control, self.seeds)["hidden32", 42]
        metrics_path = directory / "training_metrics.json"
        original = metrics_path.read_bytes()
        for mutation in ({"training_complete": False}, {"epochs_trained": 14},
                         {"optimizer_steps": 1634}, {"save_every_epoch": False}):
            with self.subTest(mutation=mutation):
                metrics_path.write_bytes(original)
                self.update_json(metrics_path, **mutation)
                with self.assertRaisesRegex(ValueError, "Incomplete checkpoint trajectory"):
                    self.select()
        metrics_path.write_bytes(original)
        (directory / "checkpoint_epoch_07.pt").unlink()
        with self.assertRaisesRegex(ValueError, "Missing epoch checkpoint"):
            self.select()

    def test_mismatched_source_identity_or_width_is_rejected(self):
        self.write_study()
        directory = run_paths(self.output, self.control, self.seeds)["hidden128", 42]
        config_path = directory / "config.json"
        metrics_path = directory / "training_metrics.json"
        originals = {path: path.read_bytes() for path in (config_path, metrics_path)}
        mutations = [(config_path, {"config_id": "hidden128"}), (config_path, {"seed": 43}),
                     (config_path, {"hidden_size": 64}), (metrics_path, {"config_id": "hidden128"}),
                     (metrics_path, {"seed": 43})]
        for path, mutation in mutations:
            with self.subTest(path=path.name, mutation=mutation):
                for original_path, data in originals.items():
                    original_path.write_bytes(data)
                self.update_json(path, **mutation)
                with self.assertRaisesRegex(ValueError, "Mismatched source run identity or width"):
                    self.select()

    def test_parameter_counts_must_match_across_the_same_widths_seeds(self):
        self.write_study()
        path = run_paths(self.output, self.control, self.seeds)["hidden64", 43] / "training_metrics.json"
        self.update_json(path, non_embedding_params=123)
        with self.assertRaisesRegex(ValueError, "Parameter counts differ"):
            self.select()

    def test_all_fifteen_history_rows_are_required(self):
        self.write_study()
        path = run_paths(self.output, self.control, self.seeds)["hidden32", 42] / "history.csv"
        lines = path.read_text().splitlines()
        path.write_text("\n".join(lines[:-1]) + "\n")
        with self.assertRaisesRegex(ValueError, "Incomplete 15-epoch history"):
            self.select()


if __name__ == "__main__":
    unittest.main()
