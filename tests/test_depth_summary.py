"""Focused validity checks for paired recurrent/classifier depth contrasts."""

import copy
import hashlib
import json
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from summarize_depth import (FACTORS, audit_selection, parameter_counts, replay_early_stopping,
                              summarize, validate_checkpoint, validate_records)
from summarize_early_stop import RULE
from test_early_stop_summary import fixture as lr_fixture


SEEDS = (42, 43, 44)


def fixture():
    original, records = lr_fixture(), {}
    improvements = {"lstm1_fc1": 0, "lstm2_fc1": 10, "lstm1_fc2": 20, "lstm2_fc2": 50}
    for name, (layers, fc) in FACTORS.items():
        for seed in SEEDS:
            run = copy.deepcopy(original[("emb_lr_3e-4", seed)])
            config, metrics = run["config"], run["metrics"]
            config.update({"config_id": name, "num_layers": layers, "fc_layers": fc, "vocab_size": 7142,
                           "code_sha256": {"neural.py": "shared-model", "train_neural.py": "shared-trainer"}})
            counts = parameter_counts(7142, 300, 128, layers, fc)
            metrics.update({**counts, "trainable_params": counts["total_params"],
                            "embedding_trainable_params": counts["embedding_params"]})
            metrics["optimizer_param_groups"] = [
                {"name": "embedding", "learning_rate": .0003, "parameter_count": counts["embedding_params"]},
                {"name": "encoder_classifier", "learning_rate": .001, "parameter_count": counts["non_embedding_params"]}]
            run["path"] = Path(f"/tmp/{name}_seed{seed}")
            for row in run["epochs"]:
                row["test_accuracy"] = (1400 + improvements[name] + row["epoch"]) / 1821
            records[(name, seed)] = run
    return records


def selection_fixture(records):
    per_run = [{"config_id": name, "seed": seed, "run_path": str(run["path"]),
                "num_layers": FACTORS[name][0], "fc_layers": FACTORS[name][1], "embedding_learning_rate": .0003,
                **replay_early_stopping(run["history"])} for (name, seed), run in records.items()]
    ranking = [{"config_id": name, "num_layers": layers, "fc_layers": fc, "n_runs": 3,
                "selected_val_accuracy_mean": .8, "selected_val_loss_mean": .4,
                "non_embedding_params": records[(name, 42)]["metrics"]["non_embedding_params"],
                "total_params": records[(name, 42)]["metrics"]["total_params"]} for name, (layers, fc) in FACTORS.items()]
    ranking.sort(key=lambda row: row["non_embedding_params"])
    return {"rule": RULE, "test_used": False, "seeds": list(SEEDS), "per_run": per_run,
            "ranking": ranking, "selected_config_id": "lstm1_fc1"}


class DepthSummaryTests(unittest.TestCase):
    def test_counts_match_independent_architecture_totals(self):
        expected = {(1, 1): (2362889, 220289), (2, 1): (2494985, 352385),
                    (1, 2): (2379401, 236801), (2, 2): (2511497, 368897)}
        for factors, counts in expected.items():
            actual = parameter_counts(7142, 300, 128, *factors)
            self.assertEqual((actual["total_params"], actual["non_embedding_params"]), counts)

    def test_paired_embeddings_and_changed_architecture_shapes_are_valid(self):
        audit = validate_records(fixture(), SEEDS)
        self.assertEqual(audit["runs_verified"], 12)
        self.assertEqual(audit["actual_epoch_checkpoint_metadata_verified"], 180)

    def test_changed_initial_embeddings_are_rejected(self):
        records = fixture()
        records[("lstm2_fc2", 43)]["metrics"]["initial_embedding_sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "Initial embeddings differ"):
            validate_records(records, SEEDS)

    def test_checkpoint_architecture_and_tensor_counts_are_audited(self):
        run = fixture()[("lstm2_fc2", 42)]
        config, metrics = copy.deepcopy(run["config"]), run["metrics"]
        vocabulary = {f"token-{index}": index for index in range(7142)}
        config["vocab_sha256"] = hashlib.sha256(json.dumps(vocabulary, sort_keys=True).encode()).hexdigest()
        model_fields = ("kind", "hidden_size", "embedding_dim", "dropout", "pooling", "trainable_embeddings", "num_layers", "fc_layers", "vocab_size")
        checkpoint = {"epoch": 1, "config": config, "model_config": {field: config[field] for field in model_fields},
                      "max_length": 128, "vocab": vocabulary, "val_loss": .6, "val_accuracy": .7,
                      "state_dict": {"embedding.weight": torch.empty(metrics["embedding_params"]),
                                     "encoder.weights": torch.empty(metrics["recurrent_params"]),
                                     "classifier.weights": torch.empty(metrics["classifier_params"])}}
        validate_checkpoint(checkpoint, config, metrics, run["history"][0])
        checkpoint["model_config"]["fc_layers"] = 1
        with self.assertRaisesRegex(ValueError, "model metadata"):
            validate_checkpoint(checkpoint, config, metrics, run["history"][0])
        checkpoint["model_config"]["fc_layers"] = 2
        checkpoint["state_dict"]["classifier.weights"] = torch.empty(1)
        with self.assertRaisesRegex(ValueError, "tensor parameter count"):
            validate_checkpoint(checkpoint, config, metrics, run["history"][0])

    def test_test_scores_cannot_select_architecture(self):
        records = fixture()
        selection = selection_fixture(records)
        expected = audit_selection(records, selection, SEEDS)
        for (name, _), run in records.items():
            for row in run["epochs"]:
                row["test_accuracy"] = 1 if name == "lstm2_fc2" else 0
        self.assertEqual(expected, audit_selection(records, selection, SEEDS))

    def test_interaction_is_paired_before_seed_aggregation(self):
        records = fixture()
        decisions, _ = audit_selection(records, selection_fixture(records), SEEDS)
        tables = summarize(records, decisions, SEEDS)
        interaction = next(row for row in tables["effects"] if row["effect"] == "interaction_difference_of_differences" and row["endpoint"] == "early_stop")
        self.assertAlmostEqual(interaction["test_accuracy_difference_pp_mean"], 100 * 20 / 1821)
        self.assertAlmostEqual(interaction["test_accuracy_difference_pp_std"], 0)
        self.assertEqual(len(tables["epoch_runs"]), 180)
        self.assertEqual(len(tables["epoch_summary"]), 60)


if __name__ == "__main__":
    unittest.main()
