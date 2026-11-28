"""Independent checks for explicit regularization and fixed-epoch endpoints.

These use tiny synthetic train/validation splits, never project test labels.
Run with: python -m unittest discover -s tests -v
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import train_neural
from neural import SentimentRNN, TextDataset, build_vocab


class ExplicitRegularizationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(73)
        torch.set_num_threads(1)

    def known_model(self, kind):
        model = SentimentRNN(kind, vocab_size=8, embedding_dim=3, hidden_size=2).double()
        with torch.no_grad():
            for parameter in model.parameters():
                values = torch.arange(parameter.numel(), dtype=torch.float64).reshape(parameter.shape)
                parameter.copy_(values.remainder(5) - 2)
        return model

    def test_explicit_penalty_value_and_gradient_scope(self):
        strength = .125
        for architecture in ("rnn", "lstm"):
            for regularizer in ("l1", "l2"):
                with self.subTest(architecture=architecture, regularizer=regularizer):
                    model = self.known_model(architecture)
                    # Independent definition of eligible scientific scope.
                    weights = [model.encoder.weight_ih_l0, model.encoder.weight_hh_l0,
                               model.classifier.weight]
                    if regularizer == "l1":
                        expected = strength * sum(weight.detach().abs().sum() for weight in weights)
                    else:
                        expected = strength / 2 * sum(weight.detach().square().sum() for weight in weights)
                    penalty = train_neural.regularization_penalty(model, regularizer, strength)
                    torch.testing.assert_close(penalty, expected, atol=1e-12, rtol=1e-12)
                    penalty.backward()
                    for weight in weights:
                        expected_gradient = strength * (weight.detach().sign() if regularizer == "l1"
                                                        else weight.detach())
                        torch.testing.assert_close(weight.grad, expected_gradient, atol=1e-12, rtol=1e-12)
                    self.assertIsNone(model.embedding.weight.grad)
                    for name, parameter in model.named_parameters():
                        if "bias" in name:
                            self.assertIsNone(parameter.grad, msg=f"Penalty unexpectedly included {name}")

    def test_no_regularizer_and_zero_strength_add_no_penalty(self):
        model = self.known_model("lstm")
        for kind, strength in (("none", 0), ("none", 1), ("l1", 0), ("l2", 0)):
            with self.subTest(kind=kind, strength=strength):
                penalty = train_neural.regularization_penalty(model, kind, strength)
                self.assertEqual(penalty.ndim, 0)
                self.assertEqual(penalty.item(), 0)
                self.assertEqual(penalty.dtype, next(model.parameters()).dtype)
                # Add an independent differentiable zero so .backward works
                # whether the implementation returns a detached zero or not.
                model.zero_grad(set_to_none=True)
                (penalty + model.classifier.weight.sum() * 0).backward()
                for parameter in model.parameters():
                    if parameter.grad is not None:
                        self.assertEqual(parameter.grad.abs().sum().item(), 0)


class FixedEpochIntegrationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        torch.set_num_threads(1)
        self.train = pd.DataFrame({"text": ["good movie", "bad film", "nice plot", "awful work"],
                                   "label": [1, 0, 1, 0]})
        self.validation = pd.DataFrame({"text": ["good plot", "bad movie"], "label": [1, 0]})
        self.vocab = build_vocab(self.train.text, min_freq=1)
        self.datasets = [TextDataset(frame.text, frame.label, self.vocab, max_length=8)
                         for frame in (self.train, self.validation)]
        self.config = {
            "config_id": "test_rnn_fixed", "seed": 42, "kind": "rnn", "hidden_size": 3,
            "dropout": 0, "max_epochs": 3, "patience": 1, "early_stopping": False,
            "regularization": "l2", "reg_lambda": .001, "primary_endpoint": "final_epoch",
            "data_sha256": {"train": "synthetic-train", "validation": "synthetic-validation",
                            "test": None},
            "device": "cpu", "num_threads": 1, "smoke": True,
        }

    def run_deferred(self, output_dir):
        # Validation is deliberately best at epoch 1. Patience=1 would stop
        # after epoch 2 if the fixed-epoch path incorrectly used early stopping.
        evaluations = []
        for epoch in range(1, 4):
            evaluations.extend([
                {"loss": .7 - epoch * .1, "accuracy": .75, "probabilities": [.5] * 4},
                {"loss": .2 + epoch * .1, "accuracy": 1 - epoch * .25,
                 "probabilities": [.5] * 2},
            ])
        original_adam = torch.optim.Adam
        optimizers = []
        def create_optimizer(*args, **kwargs):
            optimizer = original_adam(*args, **kwargs)
            optimizers.append(optimizer)
            return optimizer
        with patch.object(train_neural, "EMBEDDING_DIM", 4), \
             patch.object(train_neural, "evaluate", side_effect=evaluations) as evaluate, \
             patch.object(torch.optim, "Adam", side_effect=create_optimizer):
            train_neural.run_configuration(
                self.config, [self.train, self.validation], self.datasets, self.vocab,
                output_dir, torch.device("cpu"), resume=False, defer_test=True)
        self.assertEqual(evaluate.call_count, 6)
        self.assertEqual(len(optimizers), 1)
        self.assertTrue(all(group["weight_decay"] == 0 for group in optimizers[0].param_groups))
        return output_dir / "runs" / "test_rnn_fixed_seed42"

    def test_fixed_epochs_keep_distinct_final_and_best_without_test_predictions(self):
        with tempfile.TemporaryDirectory() as folder:
            run_dir = self.run_deferred(Path(folder))
            history = pd.read_csv(run_dir / "history.csv")
            self.assertEqual(history.epoch.tolist(), [1, 2, 3])
            torch.testing.assert_close(
                torch.tensor(history.online_train_objective.to_numpy()),
                torch.tensor((history.online_train_bce + history.online_train_penalty).to_numpy()),
                rtol=1e-5, atol=1e-7)
            best = torch.load(run_dir / "checkpoint.pt", map_location="cpu", weights_only=False)
            final = torch.load(run_dir / "checkpoint_final.pt", map_location="cpu", weights_only=False)
            self.assertEqual(best["epoch"], 1)
            self.assertEqual(final["epoch"], 3)
            self.assertTrue(any(not torch.equal(best["state_dict"][name], final["state_dict"][name])
                                for name in best["state_dict"] if name.startswith("encoder.weight")))
            training_metrics = json.loads((run_dir / "training_metrics.json").read_text())
            self.assertNotIn("test_accuracy", training_metrics)
            self.assertFalse((run_dir / "metrics.json").exists())
            self.assertEqual(list(run_dir.glob("predictions*.csv")), [])

    def test_deferred_cli_reads_train_and_validation_but_never_parses_test(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            data_dir, output_dir = base / "data", base / "outputs"
            data_dir.mkdir()
            self.train.to_csv(data_dir / "train.csv", index=False)
            self.validation.to_csv(data_dir / "validation.csv", index=False)
            # Its bytes may be hashed for provenance, but parsing these labels
            # during the validation search must be rejected by the I/O guard.
            self.validation.to_csv(data_dir / "test.csv", index=False)
            original_read_csv = pd.read_csv
            accessed = []
            def guard_test_labels(path, *args, **kwargs):
                accessed.append(Path(path).name)
                if Path(path).name == "test.csv":
                    raise AssertionError("Deferred CLI attempted to parse test labels")
                return original_read_csv(path, *args, **kwargs)
            argv = ["train_neural.py", "--defer-test", "--no-early-stopping", "--epochs", "3",
                    "--configs", "rnn_h128_d0", "--seeds", "42", "--num-threads", "1",
                    "--device", "cpu", "--output-dir", str(output_dir)]
            with patch.object(train_neural, "DATA_DIR", data_dir), \
                 patch.object(train_neural.pd, "read_csv", side_effect=guard_test_labels), \
                 patch.object(train_neural, "run_configuration", return_value={}) as run, \
                 patch.object(sys, "argv", argv):
                train_neural.main()
            self.assertEqual(accessed, ["train.csv", "validation.csv"])
            run.assert_called_once()
            config, frames, datasets = run.call_args.args[:3]
            self.assertEqual(len(frames), 2)
            self.assertEqual(len(datasets), 2)
            self.assertEqual(config["max_epochs"], 3)
            self.assertFalse(config["early_stopping"])
            self.assertEqual(config["primary_endpoint"], "final_epoch")
            self.assertTrue(run.call_args.kwargs["defer_test"])
            self.assertEqual(config["data_sha256"]["test"], train_neural.hash_file(data_dir / "test.csv"))
            experiment = json.loads((output_dir / "experiment.json").read_text())
            self.assertNotIn("test", experiment["data"]["effective_splits"])

    def test_evaluate_only_uses_saved_final_and_best_without_training(self):
        with tempfile.TemporaryDirectory() as folder:
            output_dir = Path(folder)
            run_dir = self.run_deferred(output_dir)
            data_dir = output_dir / "data"
            data_dir.mkdir()
            test = pd.DataFrame({"text": ["good movie", "not good", "bad film"], "label": [1, 0, 0]})
            test.to_csv(data_dir / "test.csv", index=False)
            immutable_files = ["checkpoint.pt", "checkpoint_final.pt", "training_metrics.json"]
            original_bytes = {name: (run_dir / name).read_bytes() for name in immutable_files}
            argv = ["train_neural.py", "--evaluate-only", "--output-dir", str(output_dir),
                    "--device", "cpu", "--num-threads", "1"]
            with patch.object(train_neural, "DATA_DIR", data_dir), \
                 patch.object(train_neural, "run_configuration", side_effect=AssertionError("Evaluation attempted training")), \
                 patch.object(torch.optim, "Adam", side_effect=AssertionError("Evaluation constructed an optimizer")), \
                 patch.object(sys, "argv", argv):
                train_neural.main()
            primary = pd.read_csv(run_dir / "predictions.csv")
            final = pd.read_csv(run_dir / "predictions_final.csv")
            pd.testing.assert_frame_equal(primary, final)
            self.assertEqual(primary.text.tolist(), test.text.tolist())
            self.assertEqual(primary.label.tolist(), test.label.tolist())
            self.assertEqual(primary.row_id.tolist(), [0, 1, 2])
            for role, filename in (("final", "checkpoint_final.pt"), ("best", "checkpoint.pt")):
                model, checkpoint = train_neural.load_checkpoint(run_dir / filename, "cpu")
                dataset = TextDataset(test.text, test.label, checkpoint["vocab"], checkpoint["max_length"])
                expected = train_neural.evaluate(model, train_neural.make_loader(dataset), torch.device("cpu"))
                actual = pd.read_csv(run_dir / f"predictions_{role}.csv")
                torch.testing.assert_close(torch.tensor(actual.prob_positive.to_numpy()),
                                           torch.tensor(expected["probabilities"], dtype=torch.float64),
                                           rtol=1e-7, atol=1e-8)
            metrics = json.loads((run_dir / "metrics.json").read_text())
            self.assertTrue(metrics["test_evaluated"])
            self.assertEqual(metrics["primary_endpoint"], "final_epoch")
            self.assertEqual(metrics["test_accuracy"], metrics["final_checkpoint_test_accuracy"])
            self.assertEqual(metrics["test_rows"], 3)
            for name, content in original_bytes.items():
                self.assertEqual((run_dir / name).read_bytes(), content)


if __name__ == "__main__":
    unittest.main()
