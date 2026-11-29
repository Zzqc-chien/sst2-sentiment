"""Standalone final-model reproduction must not depend on historical controls."""

from contextlib import redirect_stdout
import csv
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import run_final
from train_neural import hash_json


class FinalProtocolTests(unittest.TestCase):
    seeds = [42, 43, 44]

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.output = self.root / "output"

    def write_run(self, seed, output=None):
        directory = (output or self.output) / "runs" / f"final_lstm_seed{seed}"
        directory.mkdir(parents=True, exist_ok=True)
        config = {**run_final.FINAL_CONFIG, "embedding_path": "provided-glove.txt",
                  "config_id": "final_lstm", "seed": seed, "learning_rate": .001,
                  "max_epochs": 15, "early_stopping": False, "primary_endpoint": "final_epoch"}
        metrics = {"config_id": "final_lstm", "seed": seed, "training_complete": True,
                   "epochs_trained": 15, "final_epoch": 15, "optimizer_steps": 1635,
                   "planned_total_steps": 1635, "warmup_steps": 50,
                   "config_fingerprint": hash_json(config)}
        (directory / "config.json").write_text(json.dumps(config))
        (directory / "training_metrics.json").write_text(json.dumps(metrics))
        with (directory / "history.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["epoch", "train_accuracy", "train_loss", "val_accuracy", "val_loss"])
            writer.writeheader()
            for epoch in range(1, 16):
                writer.writerow({"epoch": epoch, "train_accuracy": .7 + epoch / 100,
                                 "train_loss": 1 / epoch, "val_accuracy": .8 if epoch == 2 else .7,
                                 "val_loss": .4 + .1 * abs(epoch - 2) if epoch <= 5 else .01})
        for epoch in range(1, 16):
            (directory / f"checkpoint_epoch_{epoch:02d}.pt").write_bytes(b"presence marker for mocked child training")
        return directory

    def test_fixed_final_architecture_and_schedule_match_the_confirmed_model(self):
        config = run_final.FINAL_CONFIG
        self.assertEqual((config["kind"], config["hidden_size"], config["num_layers"], config["fc_layers"]),
                         ("lstm", 128, 1, 1))
        self.assertEqual((config["embedding_dim"], config["embedding_source"], config["trainable_embeddings"]),
                         (300, "glove", True))
        self.assertEqual((config["pooling"], config["dropout"], config["regularization"]), ("last", .5, "none"))
        self.assertEqual((config["embedding_learning_rate"], config["lr_scheduler"],
                          config["warmup_ratio"], config["min_lr_ratio"]), (.0003, "warmup_cosine", .03, .01))
        self.assertTrue(config["save_every_epoch"])

    def test_validation_policy_reads_no_test_scores_and_keeps_all_requested_seeds(self):
        for seed in self.seeds:
            run = self.write_run(seed)
            for filename in ("metrics.json", "epoch_test_metrics.csv", "epoch_predictions.csv"):
                (run / filename).write_text("DO NOT READ TEST SCORES")
        selection = run_final.validation_decisions(self.output, self.seeds)
        self.assertFalse(selection["test_used"])
        self.assertEqual(selection["selected_config_id"], "final_lstm")
        self.assertEqual(selection["primary_endpoint"], "final_epoch")
        self.assertEqual([row["seed"] for row in selection["per_run"]], self.seeds)
        self.assertTrue(all(row["selected_epoch"] == 2 and row["stop_epoch"] == 5
                            for row in selection["per_run"]))

    def test_wrong_architecture_schedule_budget_identity_or_missing_snapshots_are_rejected(self):
        run = self.write_run(42)
        config_path, metrics_path = run / "config.json", run / "training_metrics.json"
        originals = {path: path.read_bytes() for path in (config_path, metrics_path)}
        mutations = [(config_path, changes) for changes in
                     ({"hidden_size": 64}, {"fc_layers": 2}, {"num_layers": 2},
                      {"pooling": "mean"}, {"lr_scheduler": "none"}, {"warmup_ratio": .1},
                      {"min_lr_ratio": .1}, {"learning_rate": .0003}, {"seed": 43})]
        mutations += [(metrics_path, changes) for changes in
                      ({"training_complete": False}, {"epochs_trained": 14},
                       {"planned_total_steps": 1634}, {"optimizer_steps": 1634},
                       {"warmup_steps": 49}, {"config_fingerprint": "wrong"})]
        for path, changes in mutations:
            with self.subTest(changes=changes):
                for source, original in originals.items():
                    source.write_bytes(original)
                path.write_text(json.dumps({**json.loads(path.read_text()), **changes}))
                with self.assertRaises(ValueError):
                    run_final.validation_decisions(self.output, [42])
        for source, original in originals.items():
            source.write_bytes(original)
        (run / "checkpoint_epoch_09.pt").unlink()
        with self.assertRaisesRegex(ValueError, "Missing final-model epoch"):
            run_final.validation_decisions(self.output, [42])

    @staticmethod
    def epoch_curve(seed):
        return [{"epoch": epoch, "test_accuracy": .6 + (seed - 42) * .01 if epoch == 2 else 1 if epoch == 7 else .7,
                 "test_loss": .5 + seed / 1000, "n": 1821} for epoch in range(1, 16)]

    def test_summary_reports_both_declared_endpoints_without_test_based_epoch_or_seed_selection(self):
        for seed in self.seeds:
            self.write_run(seed)
        selection = run_final.validation_decisions(self.output, self.seeds)
        summaries = run_final.summarize_final(
            self.output, selection, {seed: self.epoch_curve(seed) for seed in self.seeds})
        self.assertEqual([row["endpoint"] for row in summaries], list(run_final.ENDPOINTS))
        self.assertTrue(summaries[0]["is_primary"])
        self.assertFalse(summaries[1]["is_primary"])
        self.assertEqual([row["n_runs"] for row in summaries], [3, 3])
        self.assertAlmostEqual(summaries[1]["test_accuracy_mean"], .61)
        self.assertAlmostEqual(summaries[1]["test_accuracy_std"], .01)
        with (self.output / "runs.csv").open() as handle:
            runs = list(csv.DictReader(handle))
        self.assertEqual(len(runs), 6)
        self.assertEqual({int(row["epoch"]) for row in runs}, {2, 15})
        self.assertEqual({int(row["seed"]) for row in runs}, set(self.seeds))

    def test_fresh_directory_cli_orders_training_decisions_and_test_evaluation_without_old_results(self):
        data = self.root / "data"
        data.mkdir()
        frame = pd.DataFrame({"text": ["good movie", "bad movie"], "label": [1, 0]})
        for split in ("train", "validation", "test"):
            frame.to_csv(data / f"{split}.csv", index=False)
        embedding = self.root / "glove.6B.300d.txt"
        embedding.write_text("good " + " ".join(["0"] * 300) + "\n")
        events = []
        def child(command, cwd, check):
            self.assertTrue(check)
            self.assertEqual(cwd, self.root)
            self.assertIn("--no-early-stopping", command)
            self.assertEqual(command[command.index("--epochs") + 1], "15")
            self.assertNotIn("--control-dir", command)
            if "--defer-test" in command:
                self.assertFalse((self.output / "selection.json").exists())
                events.append("train")
                for seed in self.seeds:
                    self.write_run(seed)
            else:
                self.assertIn("--evaluate-only", command)
                self.assertTrue((self.output / "selection.json").exists())
                events.append("evaluate_final")
        read_csv = pd.read_csv
        def read_test(path, *args, **kwargs):
            if Path(path).name == "test.csv":
                self.assertEqual(events[:2], ["train", "evaluate_final"])
                events.append("parse_test")
            return read_csv(path, *args, **kwargs)
        def evaluate_epochs(path, test, device):
            self.assertTrue((self.output / "selection.json").exists())
            seed = int(Path(path).name.split("seed")[-1])
            events.append(f"epoch{seed}")
            self.assertEqual(len(test), 2)
            self.assertEqual(str(device), "cpu")
            return self.epoch_curve(seed)
        argv = ["run_final.py", "--embedding-path", str(embedding), "--output-dir", str(self.output),
                "--device", "cpu", "--num-threads", "1"]
        with patch.object(run_final, "ROOT", self.root), patch.object(run_final, "DATA_DIR", data), \
             patch.object(sys, "argv", argv), patch.object(run_final.subprocess, "run", side_effect=child), \
             patch.object(run_final.pd, "read_csv", side_effect=read_test), \
             patch.object(run_final, "evaluate_epoch_checkpoints", side_effect=evaluate_epochs), \
             redirect_stdout(io.StringIO()):
            run_final.main()
        self.assertEqual(events, ["train", "evaluate_final", "parse_test", "epoch42", "epoch43", "epoch44"])
        protocol = json.loads((self.output / "protocol.json").read_text())
        self.assertEqual(protocol["seeds"], self.seeds)
        self.assertEqual(protocol["primary_endpoint"], "final_epoch")
        self.assertNotIn("previous_control_dir", protocol)
        self.assertFalse((self.root / "results/depth_h128").exists())
        self.assertEqual(protocol["pretrained_source"]["input_sha256"], run_final.source_sha256(embedding))
        self.assertTrue((self.output / "summary.csv").exists())
        self.assertTrue((self.output / "runs.csv").exists())


if __name__ == "__main__":
    unittest.main()
