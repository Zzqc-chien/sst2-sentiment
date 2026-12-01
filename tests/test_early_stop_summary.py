"""Independent checks of validation-only stopping and paired LR reporting."""

import copy
from pathlib import Path
import sys
import unittest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from summarize_early_stop import (FIXED, RATES, RULE, audit_selection, epoch_tables,
                                  replay_early_stopping, validate_optimizer_groups,
                                  validate_records)


SEEDS = (42, 43, 44)


def fixture():
    records = {}
    losses = [.6, .4, .42, .43, .44, .2, .5, .51, .52, .53, .54, .55, .56, .57, .58]
    for config_id, rate in RATES.items():
        for seed in SEEDS:
            history = [{"epoch": epoch, "train_accuracy": .9, "train_loss": .25,
                        "val_loss": loss, "val_accuracy": .8 if epoch == 2 else .95 if epoch == 6 else .7}
                       for epoch, loss in enumerate(losses, 1)]
            groups = ([{"name": "all_trainable", "learning_rate": .001, "parameter_count": 1000}]
                      if rate == .001 else [{"name": "embedding", "learning_rate": rate, "parameter_count": 800},
                                           {"name": "encoder_classifier", "learning_rate": .001, "parameter_count": 200}])
            config = {**FIXED, "config_id": config_id, "seed": seed, "embedding_learning_rate": rate,
                      "embedding_path": "/tmp/fixed-vectors.txt", "embedding_sha256": "filtered-source",
                      "batch_size": 64, "optimizer": "Adam", "optimizer_weight_decay": 0.0,
                      "clip_grad_norm": 1.0, "vocab_size": 5, "vocab_sha256": "train-only-vocab",
                      "vocab_min_freq": 2, "max_vocab": 20000, "max_length": 128,
                      "effective_rows": {"train": 6920, "validation": 872},
                      "data_sha256": {"train": "train", "validation": "val", "test": "test"},
                      "device": "cuda", "num_threads": 4, "num_layers": 1, "bidirectional": False}
            metrics = {"training_complete": True, "test_evaluated": False, "epochs_trained": 15,
                       "optimizer_steps": 1635, "save_every_epoch": True, "epoch_checkpoint_epochs": list(range(1, 16)),
                       "final_val_loss": history[-1]["val_loss"], "final_val_accuracy": history[-1]["val_accuracy"],
                       "learning_rate": .001, "embedding_learning_rate": rate, "optimizer_param_groups": groups,
                       "trainable_params": 1000, "total_params": 1000, "embedding_trainable_params": 800,
                       "non_embedding_params": 200, "embedding_params": 800, "train_seconds": 10,
                       "embedding_metadata": {"trainable": True, "source_sha256": "filtered-source"},
                       "initial_embedding_sha256": f"seed-{seed}-embedding",
                       "initial_encoder_sha256": f"seed-{seed}-encoder",
                       "initial_classifier_sha256": f"seed-{seed}-classifier"}
            epochs = [{"epoch": epoch, "n": 1821, "test_accuracy": (1200 + epoch) / 1821,
                       "test_loss": .5, "test_negation_accuracy": .65, "test_no_negation_accuracy": .7}
                      for epoch in range(1, 16)]
            records[(config_id, seed)] = {"config": config, "metrics": metrics, "history": history, "epochs": epochs}
    return records


def selection_fixture(records):
    per_run = [{"config_id": config_id, "seed": seed, "embedding_learning_rate": RATES[config_id],
                **replay_early_stopping(run["history"])} for (config_id, seed), run in records.items()]
    ranking = [{"config_id": config_id, "n_runs": 3, "selected_val_loss_mean": .4,
                "selected_val_accuracy_mean": .8} for config_id in sorted(RATES)]
    return {"rule": RULE, "test_used": False, "seeds": list(SEEDS), "per_run": per_run,
            "ranking": ranking, "selected_config_id": ranking[0]["config_id"]}


class EarlyStopSummaryTests(unittest.TestCase):
    def test_replay_stops_before_later_global_best(self):
        history = fixture()[("emb_lr_1e-3", 42)]["history"]
        result = replay_early_stopping(history)
        self.assertEqual(result["selected_epoch"], 2)
        self.assertEqual(result["stop_epoch"], 5)
        self.assertEqual(result["best_val_loss"], .4)
        self.assertEqual(result["best_val_accuracy"], .8)

    def test_equal_loss_keeps_earliest_checkpoint_and_counts_patience(self):
        history = [{"epoch": epoch, "val_loss": loss, "val_accuracy": .5 + epoch / 100}
                   for epoch, loss in enumerate((.5, .4, .4, .4, .4), 1)]
        result = replay_early_stopping(history)
        self.assertEqual((result["selected_epoch"], result["stop_epoch"]), (2, 5))

    def test_valid_optimizer_rates_and_full_trajectories(self):
        result = validate_records(fixture(), SEEDS)
        self.assertEqual(result["epoch_checkpoints_verified"], 135)

    def test_lower_embedding_rate_cannot_lower_encoder_rate(self):
        metrics = copy.deepcopy(fixture()[("emb_lr_1e-4", 42)]["metrics"])
        metrics["optimizer_param_groups"][1]["learning_rate"] = .0001
        with self.assertRaisesRegex(ValueError, "base learning rate"):
            validate_optimizer_groups(metrics, .0001)

    def test_missing_epoch_test_row_is_rejected(self):
        records = fixture()
        records[("emb_lr_3e-4", 43)]["epochs"].pop(7)
        with self.assertRaisesRegex(ValueError, "all 15 ordered epochs"):
            validate_records(records, SEEDS)

    def test_test_curves_do_not_affect_epoch_or_lr_selection(self):
        records = fixture()
        selection = selection_fixture(records)
        decisions, ranking = audit_selection(records, selection, SEEDS)
        changed = copy.deepcopy(records)
        for (config_id, _), run in changed.items():
            for row in run["epochs"]:
                row["test_accuracy"] = 1 if config_id == "emb_lr_1e-4" and row["epoch"] == 15 else 0
                row["test_loss"] = 0 if row["epoch"] == 15 else 100
        self.assertEqual((decisions, ranking), audit_selection(changed, selection, SEEDS))
        selection["per_run"][0]["selected_epoch"] = 6
        with self.assertRaisesRegex(ValueError, "validation replay"):
            audit_selection(changed, selection, SEEDS)

    def test_epoch_tables_preserve_all_seeds_and_epochs(self):
        records = fixture()
        decisions, _ = audit_selection(records, selection_fixture(records), SEEDS)
        runs, summary = epoch_tables(records, decisions, SEEDS)
        self.assertEqual(len(runs), 135)
        self.assertEqual(len(summary), 45)
        self.assertEqual(sum(row["restored_checkpoint"] for row in runs), 9)
        self.assertEqual(sum(row["replay_stop_epoch"] for row in runs), 9)
        self.assertTrue(all(row["n_runs"] == 3 for row in summary))


if __name__ == "__main__":
    unittest.main()
