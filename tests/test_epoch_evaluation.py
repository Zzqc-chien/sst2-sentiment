"""Independent checks for BCE-only stopping and deferred epoch prediction audits."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import epoch_evaluation
from neural import SentimentRNN, build_vocab
from train_neural import hash_file, hash_json


class ForbiddenFutureRow(dict):
    def __getitem__(self, key):
        raise AssertionError("Stopping replay read an epoch after the stop")


class ValidationOnlyRow(dict):
    def __getitem__(self, key):
        if key not in {"epoch", "val_loss", "val_accuracy"}:
            raise AssertionError(f"Stopping replay read forbidden field {key}")
        return super().__getitem__(key)


class EarlyStoppingReplayTests(unittest.TestCase):
    @staticmethod
    def history(losses, accuracies=None):
        accuracies = accuracies if accuracies is not None else [.5] * len(losses)
        return [ValidationOnlyRow(epoch=epoch, val_loss=loss, val_accuracy=accuracy,
                                  train_loss=float("nan"), test_accuracy=object())
                for epoch, (loss, accuracy) in enumerate(zip(losses, accuracies), 1)]

    def test_bce_decides_and_future_epochs_are_never_accessed(self):
        history = self.history([.5, .4, .4, .41, .42], [.6, .65, .99, 1, 1])
        history.extend([ForbiddenFutureRow()] * 10)
        self.assertEqual(epoch_evaluation.replay_early_stopping(history), {
            "selected_epoch": 2, "stop_epoch": 5, "best_val_loss": .4,
            "best_val_accuracy": .65, "stopped_early": True})

    def test_exact_loss_ties_keep_first_epoch_and_count_towards_patience(self):
        result = epoch_evaluation.replay_early_stopping(
            self.history([.5] * 15, [.25] + [1] * 14))
        self.assertEqual(result["selected_epoch"], 1)
        self.assertEqual(result["stop_epoch"], 4)
        self.assertEqual(result["best_val_accuracy"], .25)

    def test_strict_loss_improvement_resets_the_failure_counter(self):
        result = epoch_evaluation.replay_early_stopping(
            self.history([.5, .6, .4, .4, .3, .31, .32, .33] + [.1] * 7))
        self.assertEqual(result["selected_epoch"], 5)
        self.assertEqual(result["stop_epoch"], 8)

    def test_full_budget_uses_epoch_15_without_looking_at_test_fields(self):
        result = epoch_evaluation.replay_early_stopping(
            self.history([1 / epoch for epoch in range(1, 16)]))
        self.assertEqual(result["selected_epoch"], 15)
        self.assertEqual(result["stop_epoch"], 15)
        self.assertFalse(result["stopped_early"])
        self.assertAlmostEqual(result["best_val_loss"], 1 / 15)

    def test_small_strict_improvements_are_not_hidden_by_a_minimum_delta(self):
        result = epoch_evaluation.replay_early_stopping(
            self.history([.5 - epoch * 1e-12 for epoch in range(15)]))
        self.assertEqual(result["selected_epoch"], 15)

    def test_invalid_epochs_and_nonfinite_validation_values_are_rejected(self):
        for field, value in (("epoch", 2), ("epoch", .5), ("epoch", float("nan")),
                             ("val_loss", float("nan")), ("val_loss", float("inf")),
                             ("val_loss", -.1), ("val_accuracy", float("nan")),
                             ("val_accuracy", 1.1)):
            with self.subTest(field=field, value=value):
                history = self.history([1 / epoch for epoch in range(1, 16)])
                history[0][field] = value
                with self.assertRaises(ValueError):
                    epoch_evaluation.replay_early_stopping(history)
        history = self.history([1 / epoch for epoch in range(1, 16)])
        history[4]["epoch"] = 4
        with self.assertRaisesRegex(ValueError, "contiguous"):
            epoch_evaluation.replay_early_stopping(history)

    def test_unfinished_history_and_invalid_patience_are_rejected(self):
        for history in ([], self.history([.5, .4, .3])):
            with self.subTest(history=history), self.assertRaisesRegex(ValueError, "ended"):
                epoch_evaluation.replay_early_stopping(history)
        for patience in (0, -1, True, 1.5, None):
            with self.subTest(patience=patience), self.assertRaisesRegex(ValueError, "patience"):
                epoch_evaluation.replay_early_stopping(self.history([.5] * 15), patience)


class EpochEvaluationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9)
        torch.set_num_threads(1)
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.data_dir = self.root / "data"
        self.data_dir.mkdir()
        self.run_dir = self.root / "run"
        self.run_dir.mkdir()
        self.test = pd.DataFrame({"text": ["good", "not good", "bad"], "label": [1, 0, 0]},
                                 index=[17, 3, 9])
        self.test.to_csv(self.data_dir / "test.csv", index=False)
        self.vocab = build_vocab(["good not good bad"], min_freq=1)
        self.config = {"kind": "lstm", "seed": 42, "hidden_size": 3, "dropout": 0,
                       "embedding_dim": 4, "pooling": "last", "trainable_embeddings": True,
                       "batch_size": 2, "max_length": 128, "max_epochs": 2,
                       "vocab_size": len(self.vocab), "vocab_sha256": hash_json(self.vocab),
                       "early_stopping": False, "data_sha256": {"train": "synthetic-train",
                       "validation": "synthetic-validation", "test": hash_file(self.data_dir / "test.csv")}}
        self.model_config = {key: self.config[key] for key in
                             ("kind", "hidden_size", "dropout", "embedding_dim", "pooling", "trainable_embeddings")}
        self.model_config["vocab_size"] = len(self.vocab)
        (self.run_dir / "config.json").write_text(json.dumps(self.config))
        self.training = {"training_complete": True, "config_fingerprint": hash_json(self.config),
                         "epochs_trained": 2, "final_epoch": 2, "train_sha256": "synthetic-train"}
        (self.run_dir / "training_metrics.json").write_text(json.dumps(self.training))
        self.history = [{"epoch": 1, "val_loss": .6, "val_accuracy": .5},
                        {"epoch": 2, "val_loss": .5, "val_accuracy": .6}]
        pd.DataFrame(self.history).to_csv(self.run_dir / "history.csv", index=False)
        for epoch, logit in ((1, -2), (2, 2)):
            model = SentimentRNN(**self.model_config)
            with torch.no_grad():
                model.classifier.weight.zero_()
                model.classifier.bias.fill_(logit)
            torch.save({"model_config": self.model_config, "state_dict": model.state_dict(),
                        "config": self.config, "vocab": self.vocab, "max_length": 128,
                        "epoch": epoch, "checkpoint_role": "epoch",
                        "val_loss": self.history[epoch - 1]["val_loss"],
                        "val_accuracy": self.history[epoch - 1]["val_accuracy"]},
                       self.run_dir / f"checkpoint_epoch_{epoch:02d}.pt")
        self.data_patch = patch.object(epoch_evaluation, "DATA_DIR", self.data_dir)
        self.data_patch.start()
        self.addCleanup(self.data_patch.stop)

    def evaluate(self, frame=None):
        return epoch_evaluation.evaluate_epoch_checkpoints(
            self.run_dir, self.test if frame is None else frame, torch.device("cpu"))

    def edit_checkpoint(self, change, epoch=2):
        path = self.run_dir / f"checkpoint_epoch_{epoch:02d}.pt"
        checkpoint = torch.load(path, weights_only=False)
        change(checkpoint)
        torch.save(checkpoint, path)

    def test_predictions_reproduce_metrics_and_preserve_source_order(self):
        before = {name: hash_file(self.run_dir / name) for name in
                  ("config.json", "training_metrics.json", "history.csv")}
        rows = self.evaluate()
        self.assertEqual([row["epoch"] for row in rows], [1, 2])
        self.assertEqual([row["n"] for row in rows], [3, 3])
        self.assertEqual([row["test_accuracy"] for row in rows], [2 / 3, 1 / 3])
        self.assertEqual([row["test_negation_accuracy"] for row in rows], [1, 0])
        self.assertEqual([row["test_no_negation_accuracy"] for row in rows], [.5, .5])
        for row, logit in zip(rows, (-2, 2)):
            expected_bce = float(np.mean([np.logaddexp(0, logit) - label * logit
                                          for label in self.test.label]))
            self.assertAlmostEqual(row["test_loss"], expected_bce, places=6)
        predictions = pd.read_csv(self.run_dir / "epoch_predictions.csv")
        self.assertEqual(len(predictions), 6)
        self.assertEqual(predictions.row_id.tolist(), [0, 1, 2, 0, 1, 2])
        self.assertEqual(predictions.label.tolist(), [1, 0, 0, 1, 0, 0])
        self.assertEqual(predictions.pred.tolist(), [0, 0, 0, 1, 1, 1])
        for row in rows:
            epoch_rows = predictions[predictions.epoch == row["epoch"]]
            self.assertEqual(float((epoch_rows.pred == epoch_rows.label).mean()), row["test_accuracy"])
        manifest = json.loads((self.run_dir / "epoch_test_evaluation.json").read_text())
        self.assertEqual(manifest["test_csv_sha256"], self.config["data_sha256"]["test"])
        self.assertEqual(manifest["epochs_evaluated"], 2)
        self.assertEqual(len(manifest["checkpoints"]), 2)
        self.assertFalse(manifest["checkpoint_selection_uses_test"])
        self.assertEqual(manifest["metrics_sha256"], hash_file(self.run_dir / "epoch_test_metrics.csv"))
        self.assertEqual(before, {name: hash_file(self.run_dir / name) for name in before})

    def test_checkpoint_epoch_metadata_mismatch_is_rejected(self):
        self.edit_checkpoint(lambda checkpoint: checkpoint.update(epoch=1))
        with self.assertRaisesRegex(ValueError, "epoch metadata"):
            self.evaluate()
        self.assertFalse((self.run_dir / "epoch_test_metrics.csv").exists())

    def test_checkpoint_config_model_vocab_and_validation_mismatches_are_rejected(self):
        path = self.run_dir / "checkpoint_epoch_02.pt"
        original = path.read_bytes()
        mutations = [
            ("configuration", lambda c: c["config"].update(seed=99)),
            ("model configuration", lambda c: c["model_config"].update(dropout=.5)),
            ("vocabulary", lambda c: c["vocab"].update(good=c["vocab"]["bad"], bad=c["vocab"]["good"])),
            ("val_loss", lambda c: c.update(val_loss=.4)),
        ]
        for message, mutation in mutations:
            with self.subTest(mismatch=message):
                path.write_bytes(original)
                self.edit_checkpoint(mutation)
                with self.assertRaisesRegex(ValueError, message):
                    self.evaluate()

    def test_source_hash_dataframe_reordering_and_subset_drift_are_rejected(self):
        for frame in (self.test.iloc[::-1], self.test.iloc[:2], self.test.assign(label=[0, 0, 0])):
            with self.subTest(frame=frame.to_dict("records")), self.assertRaisesRegex(ValueError, "dataframe"):
                self.evaluate(frame)
        (self.data_dir / "test.csv").write_text("text,label\ngood,1\n")
        with self.assertRaisesRegex(ValueError, "data hash"):
            self.evaluate()

    def test_incomplete_training_or_fingerprint_mismatch_is_rejected(self):
        for mutation in ({"training_complete": False}, {"config_fingerprint": "wrong"},
                         {"epochs_trained": 1}, {"final_epoch": 1}):
            with self.subTest(mutation=mutation):
                (self.run_dir / "training_metrics.json").write_text(json.dumps({**self.training, **mutation}))
                with self.assertRaises(ValueError):
                    self.evaluate()

    def test_incomplete_checkpoint_series_or_history_is_rejected(self):
        path = self.run_dir / "checkpoint_epoch_02.pt"
        path.unlink()
        with self.assertRaisesRegex(ValueError, "Missing per-epoch"):
            self.evaluate()
        pd.DataFrame(self.history[:1]).to_csv(self.run_dir / "history.csv", index=False)
        with self.assertRaisesRegex(ValueError, "History"):
            self.evaluate()


if __name__ == "__main__":
    unittest.main()
