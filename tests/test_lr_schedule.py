"""Validate scheduled LR values actually consumed by Adam, without test data."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lr_schedule import (compute_warmup_steps, learning_rate_factor,
                         set_optimizer_learning_rates, validate_schedule_parameters)
from neural import TextDataset, build_vocab
import train_neural


class LearningRateScheduleTests(unittest.TestCase):
    def test_prespecified_1635_update_schedule_has_exact_boundaries_and_monotonic_phases(self):
        self.assertEqual(compute_warmup_steps(1635, .03), 50)
        factors = [learning_rate_factor(step, 1635, "warmup_cosine", .03, .01)
                   for step in range(1, 1636)]
        self.assertEqual(factors[0], .02)
        self.assertEqual(factors[49], 1.)
        self.assertEqual(factors[-1], .01)
        self.assertTrue(all(a < b for a, b in zip(factors[:49], factors[1:50])))
        self.assertTrue(all(a > b for a, b in zip(factors[49:-1], factors[50:])))
        self.assertTrue(all(.01 <= factor <= 1 for factor in factors))
        self.assertAlmostEqual(.001 * factors[0], .00002)
        self.assertAlmostEqual(.0003 * factors[0], .000006)
        self.assertAlmostEqual(.001 * factors[-1], .00001)
        self.assertAlmostEqual(.0003 * factors[-1], .000003)

    def test_schedule_does_not_consume_rng_and_group_rates_do_not_compound(self):
        random.seed(123)
        torch.manual_seed(123)
        python_rng, torch_rng = random.getstate(), torch.get_rng_state().clone()
        for step in range(1, 10):
            learning_rate_factor(step, 10, "warmup_cosine", .3, .01)
        self.assertEqual(random.getstate(), python_rng)
        torch.testing.assert_close(torch.get_rng_state(), torch_rng, rtol=0, atol=0)
        optimizer = SimpleNamespace(param_groups=[{"lr": .0003}, {"lr": .001}])
        peaks = [.0003, .001]
        set_optimizer_learning_rates(optimizer, peaks, .2)
        set_optimizer_learning_rates(optimizer, peaks, .5)
        self.assertEqual([group["lr"] for group in optimizer.param_groups], [.00015, .0005])
        self.assertEqual(peaks, [.0003, .001])

    def test_validation_and_tiny_horizon_do_not_restrict_fixed_lr(self):
        for scheduler in ("unknown", None, [], True):
            with self.subTest(scheduler=scheduler), self.assertRaisesRegex(ValueError, "lr_scheduler"):
                validate_schedule_parameters(scheduler)
        for field, invalid in (("warmup_ratio", [-.1, 1, True, float("inf"), None]),
                               ("min_lr_ratio", [-.1, 1.1, True, float("nan"), None])):
            for value in invalid:
                with self.subTest(field=field, value=value), self.assertRaisesRegex(ValueError, field):
                    validate_schedule_parameters(**{field: value})
        for step in (0, 1636, True, 1.5):
            with self.subTest(step=step), self.assertRaisesRegex(ValueError, "step"):
                learning_rate_factor(step, 1635)
        with self.assertRaisesRegex(ValueError, "leave at least one"):
            learning_rate_factor(1, 1, "warmup_cosine")
        self.assertEqual(learning_rate_factor(1, 1, "none", .99), 1)
        self.assertEqual(learning_rate_factor(10, 10, "none", .99, 0), 1)
        # Zero warmup is a supported cosine-only boundary, with a finite floor.
        self.assertEqual(learning_rate_factor(10, 10, "warmup_cosine", 0, .01), .01)


class ScheduledTrainingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.train = pd.DataFrame({"text": ["good movie", "bad movie", "good plot", "bad plot"],
                                   "label": [1, 0, 1, 0]})
        self.validation = pd.DataFrame({"text": ["good plot", "bad movie"], "label": [1, 0]})
        self.vocab = build_vocab(self.train.text, min_freq=1)
        self.datasets = [TextDataset(frame.text, frame.label, self.vocab)
                         for frame in (self.train, self.validation)]

    def run_training(self, output, scheduler=None, trainable=True):
        config = {"config_id": "tiny", "seed": 42, "kind": "lstm", "hidden_size": 3,
                  "embedding_dim": 4, "dropout": .3, "max_epochs": 3,
                  "patience": 3, "early_stopping": False, "primary_endpoint": "final_epoch",
                  "embedding_learning_rate": .0003, "learning_rate": .001,
                  "trainable_embeddings": trainable, "save_every_epoch": True,
                  "data_sha256": {"train": "synthetic", "validation": "synthetic", "test": None}}
        if scheduler is not None:
            config.update(lr_scheduler=scheduler, warmup_ratio=.5, min_lr_ratio=.01)
        observed = []
        original_step = torch.optim.Adam.step
        def observed_step(optimizer, *args, **kwargs):
            observed.append([group["lr"] for group in optimizer.param_groups])
            return original_step(optimizer, *args, **kwargs)
        with patch.object(train_neural, "BATCH_SIZE", 2), \
             patch.object(torch.optim.Adam, "step", new=observed_step), \
             patch.object(train_neural, "evaluate_trained_run", side_effect=AssertionError("test evaluation")), \
             redirect_stdout(io.StringIO()):
            metrics = train_neural.run_configuration(
                config, [self.train, self.validation], self.datasets, self.vocab,
                output, torch.device("cpu"), resume=False, defer_test=True)
        return metrics, output / "runs/tiny_seed42", observed

    def test_logged_scheduled_rates_are_consumed_before_each_adam_update(self):
        with tempfile.TemporaryDirectory() as folder:
            metrics, run, observed = self.run_training(Path(folder), "warmup_cosine")
            log = pd.read_csv(run / "lr_history.csv")
            self.assertEqual(log.columns.tolist(), ["step", "epoch", "factor", "embedding_lr", "encoder_classifier_lr"])
            self.assertEqual(log.step.tolist(), list(range(1, 7)))
            self.assertEqual(log.epoch.tolist(), [1, 1, 2, 2, 3, 3])
            self.assertEqual(metrics["planned_total_steps"], 6)
            self.assertEqual(metrics["warmup_steps"], 3)
            self.assertEqual(metrics["optimizer_steps"], metrics["lr_history_rows"])
            for index, row in enumerate(log.to_dict("records")):
                factor = learning_rate_factor(index + 1, 6, "warmup_cosine", .5, .01)
                self.assertAlmostEqual(row["factor"], factor)
                self.assertEqual(observed[index], [.0003 * factor, .001 * factor])
                self.assertAlmostEqual(row["embedding_lr"], observed[index][0])
                self.assertAlmostEqual(row["encoder_classifier_lr"], observed[index][1])
            self.assertEqual([group["learning_rate"] for group in metrics["optimizer_param_groups"]], [.0003, .001])
            self.assertEqual([group["learning_rate"] for group in metrics["first_optimizer_param_groups"]], observed[0])
            self.assertEqual([group["learning_rate"] for group in metrics["final_optimizer_param_groups"]], observed[-1])
            self.assertFalse(metrics["test_evaluated"])
            self.assertEqual(list(run.glob("predictions*.csv")), [])

    def test_none_does_not_assign_group_rates_or_change_default_trajectory(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            with patch.object(train_neural, "set_optimizer_learning_rates", side_effect=AssertionError("fixed LR changed")):
                default, default_run, first_observed = self.run_training(base / "default")
                rng = torch.get_rng_state().clone()
                explicit, explicit_run, second_observed = self.run_training(base / "explicit", "none")
            torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)
            self.assertEqual(first_observed, second_observed)
            self.assertEqual(first_observed, [[.0003, .001]] * 6)
            first = torch.load(default_run / "checkpoint_final.pt", weights_only=True)["state_dict"]
            second = torch.load(explicit_run / "checkpoint_final.pt", weights_only=True)["state_dict"]
            for name, values in first.items():
                torch.testing.assert_close(values, second[name], rtol=0, atol=0)
            a = pd.read_csv(default_run / "history.csv").drop(columns="epoch_seconds")
            b = pd.read_csv(explicit_run / "history.csv").drop(columns="epoch_seconds")
            pd.testing.assert_frame_equal(a, b, check_exact=True)
            self.assertNotIn("factor", a.columns)
            self.assertNotIn("embedding_lr", a.columns)
            self.assertEqual(explicit["warmup_steps"], 0)
            self.assertEqual(default["lr_scheduler"], "none")

    def test_frozen_embedding_log_is_missing_instead_of_inventing_a_group(self):
        with tempfile.TemporaryDirectory() as folder:
            metrics, run, observed = self.run_training(Path(folder), "warmup_cosine", trainable=False)
            log = pd.read_csv(run / "lr_history.csv")
            self.assertTrue(log.embedding_lr.isna().all())
            self.assertEqual([group["name"] for group in metrics["optimizer_param_groups"]], ["encoder_classifier"])
            self.assertTrue(all(len(rates) == 1 for rates in observed))
            self.assertAlmostEqual(observed[-1][0], .00001)

    def test_configuration_defaults_validation_and_schedule_source_fingerprint(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "configs.json"
            base = {"kind": "lstm", "hidden_size": 3, "dropout": .3}
            path.write_text(json.dumps({"tiny": base}))
            config = train_neural.load_configurations(path)["tiny"]
            self.assertEqual((config["lr_scheduler"], config["warmup_ratio"], config["min_lr_ratio"]), ("none", .03, .01))
            for field, value in (("lr_scheduler", "invalid"), ("warmup_ratio", 1), ("min_lr_ratio", -.1)):
                path.write_text(json.dumps({"tiny": {**base, field: value}}))
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                    train_neural.load_configurations(path)
            # Exercise actual CLI provenance instead of inspecting source text:
            # fixed and varied rates must fingerprint the same schedule module.
            data, output = Path(folder) / "data", Path(folder) / "output"
            data.mkdir()
            self.train.to_csv(data / "train.csv", index=False)
            self.validation.to_csv(data / "validation.csv", index=False)
            (data / "test.csv").write_text("test must not be parsed\n")
            path.write_text(json.dumps({
                "fixed": {**base, "embedding_dim": 4, "lr_scheduler": "none"},
                "cosine": {**base, "embedding_dim": 4, "lr_scheduler": "warmup_cosine"}}))
            argv = ["train_neural.py", "--config-file", str(path), "--defer-test",
                    "--no-early-stopping", "--epochs", "2", "--seeds", "42", "--device", "cpu",
                    "--num-threads", "1", "--output-dir", str(output)]
            with patch.object(train_neural, "DATA_DIR", data), patch.object(sys, "argv", argv), \
                 redirect_stdout(io.StringIO()):
                train_neural.main()
            fixed = json.loads((output / "runs/fixed_seed42/config.json").read_text())
            cosine = json.loads((output / "runs/cosine_seed42/config.json").read_text())
            self.assertEqual(fixed["code_sha256"], cosine["code_sha256"])
            self.assertEqual(fixed["code_sha256"]["lr_schedule.py"],
                             train_neural.hash_file(Path(train_neural.__file__).with_name("lr_schedule.py")))


if __name__ == "__main__":
    unittest.main()
