"""Checks for differential learning rates and deferred per-epoch checkpoints."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from neural import SentimentRNN, TextDataset, build_vocab
import train_neural


class OptimizerRateTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(31)
        torch.set_num_threads(1)

    def test_distinct_rates_cover_each_trainable_parameter_exactly_once(self):
        model = SentimentRNN("lstm", 8, embedding_dim=4, hidden_size=3)
        optimizer, metadata = train_neural.build_optimizer(model, .001, .0001)
        self.assertEqual([group["lr"] for group in optimizer.param_groups], [.0001, .001])
        self.assertEqual([group["name"] for group in metadata], ["embedding", "encoder_classifier"])
        self.assertEqual(metadata[0]["parameter_count"], model.embedding.weight.numel())
        actual = [id(parameter) for group in optimizer.param_groups for parameter in group["params"]]
        self.assertEqual(len(actual), len(set(actual)))
        self.assertEqual(set(actual), {id(p) for p in model.parameters() if p.requires_grad})
        self.assertEqual(sum(group["parameter_count"] for group in metadata),
                         sum(p.numel() for p in model.parameters()))

    def test_equal_rates_preserve_legacy_order_and_updates(self):
        torch.manual_seed(42)
        legacy = SentimentRNN("lstm", 8, embedding_dim=4, hidden_size=3)
        torch.manual_seed(42)
        current = SentimentRNN("lstm", 8, embedding_dim=4, hidden_size=3)
        old_optimizer = torch.optim.Adam(legacy.parameters(), lr=.001, weight_decay=0)
        new_optimizer, metadata = train_neural.build_optimizer(current, .001, .001)
        self.assertEqual(len(new_optimizer.param_groups), 1)
        self.assertEqual([id(p) for p in new_optimizer.param_groups[0]["params"]],
                         [id(p) for p in current.parameters()])
        self.assertEqual(metadata[0]["name"], "all_trainable")
        ids = torch.tensor([[2, 3], [4, 5]])
        labels = torch.tensor([1., 0.])
        for _ in range(3):
            for model, optimizer in ((legacy, old_optimizer), (current, new_optimizer)):
                optimizer.zero_grad(set_to_none=True)
                torch.nn.functional.binary_cross_entropy_with_logits(
                    model(ids, torch.tensor([2, 2])), labels).backward()
                optimizer.step()
        for name, values in legacy.state_dict().items():
            torch.testing.assert_close(values, current.state_dict()[name], rtol=0, atol=0)

    def test_lower_embedding_rate_preserves_other_adam_updates_and_omits_frozen_group(self):
        torch.manual_seed(42)
        standard = SentimentRNN("lstm", 8, embedding_dim=4, hidden_size=3)
        torch.manual_seed(42)
        differential = SentimentRNN("lstm", 8, embedding_dim=4, hidden_size=3)
        old_optimizer, _ = train_neural.build_optimizer(standard, .001, .001)
        new_optimizer, _ = train_neural.build_optimizer(differential, .001, .0001)
        # Identical prescribed gradients isolate optimizer LR behavior from
        # subsequent model-dependent changes in backpropagated gradients.
        for first, second in zip(standard.parameters(), differential.parameters()):
            first.grad = torch.full_like(first, .25)
            second.grad = torch.full_like(second, .25)
        old_optimizer.step()
        new_optimizer.step()
        for name, values in standard.state_dict().items():
            if name != "embedding.weight":
                torch.testing.assert_close(values, differential.state_dict()[name], rtol=0, atol=0)
        self.assertFalse(torch.equal(standard.embedding.weight, differential.embedding.weight))
        frozen = SentimentRNN("lstm", 8, embedding_dim=4, hidden_size=3,
                              trainable_embeddings=False)
        optimizer, metadata = train_neural.build_optimizer(frozen, .001, .0001)
        self.assertEqual(len(optimizer.param_groups), 1)
        self.assertEqual(optimizer.param_groups[0]["lr"], .001)
        self.assertEqual(metadata[0]["name"], "encoder_classifier")
        self.assertNotIn(id(frozen.embedding.weight),
                         {id(p) for group in optimizer.param_groups for p in group["params"]})


class EpochCheckpointTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.train = pd.DataFrame({
            "text": ["good movie", "bad movie", "nice good plot", "awful bad plot",
                     "good acting", "bad acting"], "label": [1, 0, 1, 0, 1, 0]})
        self.validation = pd.DataFrame({"text": ["good plot", "bad plot"], "label": [1, 0]})
        self.vocab = build_vocab(self.train.text, min_freq=1)
        self.datasets = [TextDataset(frame.text, frame.label, self.vocab)
                         for frame in (self.train, self.validation)]

    def run_training(self, output, save_every_epoch, epochs=3, resume=False):
        config = {"config_id": "tiny", "seed": 42, "kind": "lstm", "hidden_size": 3,
                  "embedding_dim": 4, "dropout": .35, "pooling": "last",
                  "learning_rate": .001, "embedding_learning_rate": .0001,
                  "save_every_epoch": save_every_epoch, "max_epochs": epochs,
                  "patience": 1, "early_stopping": False, "primary_endpoint": "final_epoch",
                  "regularization": "none", "reg_lambda": 0.0,
                  "data_sha256": {"train": "synthetic", "validation": "synthetic", "test": None},
                  "device": "cpu", "num_threads": 1, "smoke": True}
        with redirect_stdout(io.StringIO()), patch.object(
                train_neural, "evaluate_trained_run", side_effect=AssertionError("Test evaluation during training")):
            metrics = train_neural.run_configuration(
                config, [self.train, self.validation], self.datasets, self.vocab,
                output, torch.device("cpu"), resume=resume, defer_test=True)
        return metrics, output / "runs/tiny_seed42"

    def load(self, path):
        return torch.load(path, map_location="cpu", weights_only=False)

    def test_every_epoch_is_saved_without_changing_weights_rng_or_training_prefix(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            plain, plain_dir = self.run_training(base / "plain", False)
            plain_rng = torch.get_rng_state().clone()
            saved, saved_dir = self.run_training(base / "saved", True)
            torch.testing.assert_close(plain_rng, torch.get_rng_state(), rtol=0, atol=0)
            plain_weights = self.load(plain_dir / "checkpoint_final.pt")["state_dict"]
            final_weights = self.load(saved_dir / "checkpoint_final.pt")["state_dict"]
            for name, values in plain_weights.items():
                torch.testing.assert_close(values, final_weights[name], rtol=0, atol=0)
            self.assertEqual(list(plain_dir.glob("checkpoint_epoch_*.pt")), [])
            self.assertEqual(saved["epoch_checkpoint_epochs"], [1, 2, 3])
            self.assertEqual(saved["embedding_learning_rate"], .0001)
            self.assertEqual(saved["learning_rate"], .001)
            self.assertEqual([row["learning_rate"] for row in saved["optimizer_param_groups"]], [.0001, .001])
            for epoch in range(1, 4):
                snapshot = self.load(saved_dir / f"checkpoint_epoch_{epoch:02d}.pt")
                self.assertEqual(snapshot["epoch"], epoch)
                self.assertEqual(snapshot["checkpoint_role"], "epoch")
                self.assertLessEqual(snapshot["best_epoch"], epoch)
                self.assertEqual(snapshot["vocab"], self.vocab)
                if epoch < 3:
                    _, prefix_dir = self.run_training(base / f"prefix{epoch}", False, epochs=epoch)
                    prefix = self.load(prefix_dir / "checkpoint_final.pt")["state_dict"]
                    for name, values in prefix.items():
                        torch.testing.assert_close(values, snapshot["state_dict"][name], rtol=0, atol=0)
            self.assertFalse(saved["test_evaluated"])
            self.assertNotIn("test_accuracy", saved)
            self.assertEqual(list(saved_dir.glob("predictions*.csv")), [])

    def test_resume_restarts_if_an_epoch_snapshot_is_missing(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            _, run_dir = self.run_training(output, True)
            original_final = self.load(run_dir / "checkpoint_final.pt")["state_dict"]
            with patch.object(train_neural, "build_optimizer", wraps=train_neural.build_optimizer) as build:
                self.run_training(output, True, resume=True)
                build.assert_not_called()
            (run_dir / "checkpoint_epoch_02.pt").unlink()
            with patch.object(train_neural, "build_optimizer", wraps=train_neural.build_optimizer) as build:
                self.run_training(output, True, resume=True)
                build.assert_called_once()
            self.assertTrue((run_dir / "checkpoint_epoch_02.pt").exists())
            recovered = self.load(run_dir / "checkpoint_final.pt")["state_dict"]
            for name, values in original_final.items():
                torch.testing.assert_close(values, recovered[name], rtol=0, atol=0)

    def test_deferred_cli_saves_snapshots_without_parsing_test_data(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            data, output = base / "data", base / "output"
            data.mkdir()
            self.train.to_csv(data / "train.csv", index=False)
            self.validation.to_csv(data / "validation.csv", index=False)
            (data / "test.csv").write_text("these test bytes must never be parsed\n")
            configs = base / "configs.json"
            configs.write_text(json.dumps({"tiny": {
                "kind": "lstm", "hidden_size": 3, "embedding_dim": 4, "dropout": .2,
                "embedding_learning_rate": .0001, "save_every_epoch": True}}))
            original_read = pd.read_csv
            accessed = []
            def guarded_read(path, *args, **kwargs):
                accessed.append(Path(path).name)
                if Path(path).name == "test.csv":
                    raise AssertionError("Test data parsed before trajectory evaluation")
                return original_read(path, *args, **kwargs)
            argv = ["train_neural.py", "--config-file", str(configs), "--defer-test",
                    "--no-early-stopping", "--epochs", "3", "--seeds", "42", "--device", "cpu",
                    "--num-threads", "1", "--output-dir", str(output)]
            with patch.object(train_neural, "DATA_DIR", data), \
                 patch.object(train_neural.pd, "read_csv", side_effect=guarded_read), \
                 patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()):
                train_neural.main()
            self.assertEqual(accessed, ["train.csv", "validation.csv"])
            run_dir = output / "runs/tiny_seed42"
            self.assertEqual(len(list(run_dir.glob("checkpoint_epoch_*.pt"))), 3)
            metrics = json.loads((run_dir / "training_metrics.json").read_text())
            self.assertFalse(metrics["test_evaluated"])


class EpochConfigurationTests(unittest.TestCase):
    def test_defaults_and_strict_validation(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "configs.json"
            base = {"kind": "lstm", "hidden_size": 3, "dropout": .2}
            path.write_text(json.dumps({"tiny": base}))
            config = train_neural.load_configurations(path)["tiny"]
            self.assertEqual(config["embedding_learning_rate"], .001)
            self.assertIs(config["save_every_epoch"], False)
            for field, values in (("embedding_learning_rate", [0, -.1, float("nan"), float("inf"), True, None, ".001"]),
                                  ("save_every_epoch", [0, 1, "true", None])):
                for value in values:
                    with self.subTest(field=field, value=value):
                        path.write_text(json.dumps({"tiny": {**base, field: value}}))
                        with self.assertRaisesRegex(ValueError, field):
                            train_neural.load_configurations(path)


if __name__ == "__main__":
    unittest.main()
