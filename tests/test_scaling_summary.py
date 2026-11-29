"""Scientific-validity checks for the source/dimension/width comparison audit."""

import copy
from pathlib import Path
import sys
import unittest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from summarize_scaling import (FACTORS, audit_selection, expected_parameters,
                               summarize_records, validate_run_records)


SEEDS = (42, 43, 44)


def fixture():
    assets = {}
    for name, dimension in (("old100", 100), ("old300", 300), ("dolma300", 300)):
        assets[name] = {"dimension": dimension, "filtered_path": f"/tmp/{name}.txt",
                        "filtered_sha256": f"{name}-filtered", "filtered_rows": 8,
                        "train_sha256": "training-data", "vocab_sha256": "train-vocabulary",
                        "pretraining_tokens": 220_000_000_000 if name == "dolma300" else 6_000_000_000,
                        "source_vocabulary_size": 1_200_000 if name == "dolma300" else 400_000}
    records = {}
    val_bases = dict(zip(FACTORS, (.80, .81, .82, .84, .83)))
    test_bases = dict(zip(FACTORS, (.80, .83, .84, .85, .84)))
    for config_id, factor in FACTORS.items():
        asset = assets[factor["source_asset"]]
        for index, seed in enumerate(SEEDS):
            config = {"config_id": config_id, "seed": seed, "kind": "lstm", "dropout": .5,
                      "embedding_source": "glove", "pooling": "last", "trainable_embeddings": True,
                      "regularization": "none", "reg_lambda": 0.0, "max_epochs": 15,
                      "batch_size": 64, "learning_rate": .001, "optimizer": "Adam",
                      "optimizer_weight_decay": 0.0, "early_stopping": False,
                      "primary_endpoint": "final_epoch", "vocab_size": 10,
                      "vocab_sha256": "train-vocabulary", "vocab_min_freq": 2,
                      "max_vocab": 20000, "max_length": 128,
                      "effective_rows": {"train": 6920, "validation": 872},
                      "data_sha256": {"train": "training-data", "validation": "validation-data", "test": "test-data"},
                      "clip_grad_norm": 1.0, "num_layers": 1, "bidirectional": False,
                      "device": "cuda:0", "num_threads": 4,
                      "embedding_dim": factor["embedding_dim"], "hidden_size": factor["hidden_size"],
                      "embedding_path": asset["filtered_path"], "embedding_sha256": asset["filtered_sha256"]}
            parameters = expected_parameters(config["vocab_size"], config["embedding_dim"], config["hidden_size"])
            validation, test = val_bases[config_id] + index * .01, test_bases[config_id] + index * .02
            metrics = {"training_complete": True, "test_evaluated": True, "primary_endpoint": "final_epoch",
                       "epochs_trained": 15, "final_epoch": 15, "optimizer_steps": 1635,
                       "trainable_params": parameters["total_params"], **parameters,
                       "final_val_accuracy": validation, "final_val_loss": .5 - index * .01,
                       "test_accuracy": test, "final_checkpoint_test_accuracy": test, "test_loss": .6,
                       "test_negation_accuracy": .75, "test_no_negation_accuracy": .85,
                       "best_val_accuracy": validation, "best_val_loss": .5 - index * .01, "best_epoch": 15,
                       "best_checkpoint_test_accuracy": test, "best_checkpoint_test_loss": .6,
                       "train_seconds": 10.0, "epoch_seconds_median": .6, "test_rows": 1821,
                       "initial_embedding_sha256": f"{factor['source_asset']}-{seed}-embedding",
                       "initial_encoder_sha256": f"{config['embedding_dim']}-{config['hidden_size']}-{seed}-encoder",
                       "initial_classifier_sha256": f"{config['embedding_dim']}-{config['hidden_size']}-{seed}-classifier",
                       "embedding_metadata": {"trainable": True, "source_sha256": asset["filtered_sha256"], "source_rows": 8}}
            records[(config_id, seed)] = {"config": config, "metrics": metrics,
                                           "history": [{"epoch": epoch, "train_accuracy": .9, "train_loss": .2,
                                                        "val_accuracy": validation, "val_loss": .5 - index * .01}
                                                       for epoch in range(1, 16)]}
    return records, assets


def recorded_selection(records):
    ranking = []
    for config_id in FACTORS:
        metrics = [records[(config_id, seed)]["metrics"] for seed in SEEDS]
        ranking.append({"config_id": config_id, "n_runs": 3,
                        "final_val_accuracy_mean": sum(m["final_val_accuracy"] for m in metrics) / 3,
                        "final_val_loss_mean": sum(m["final_val_loss"] for m in metrics) / 3,
                        "non_embedding_params": metrics[0]["non_embedding_params"],
                        "total_params": metrics[0]["total_params"]})
    ranking.sort(key=lambda row: (-round(row["final_val_accuracy_mean"], 12), row["final_val_loss_mean"],
                                  row["non_embedding_params"], row["config_id"]))
    return {"test_used": False, "primary_endpoint": "final_epoch", "seeds": list(SEEDS),
            "selected_config_id": ranking[0]["config_id"], "ranking": ranking}


class ScalingAuditTests(unittest.TestCase):
    def test_valid_pairing_and_source_dimensions_pass(self):
        records, assets = fixture()
        audit = validate_run_records(records, assets, SEEDS)
        self.assertEqual(audit["runs_verified"], 15)
        self.assertTrue(audit["matched_source_encoder_classifier_initialization"])

    def test_source_comparison_rejects_mismatched_encoder_initialization(self):
        records, assets = fixture()
        records[("dolma300_h128", 42)]["metrics"]["initial_encoder_sha256"] = "different-initialization"
        with self.assertRaisesRegex(ValueError, "mismatched initial weights"):
            validate_run_records(records, assets, SEEDS)

    def test_width_comparison_rejects_different_initial_embeddings(self):
        records, assets = fixture()
        records[("dolma300_h512", 43)]["metrics"]["initial_embedding_sha256"] = "different-embedding"
        with self.assertRaisesRegex(ValueError, "share initial Dolma embeddings"):
            validate_run_records(records, assets, SEEDS)

    def test_wrong_update_budget_is_rejected(self):
        records, assets = fixture()
        records[("old100_h128", 44)]["metrics"]["optimizer_steps"] = 1634
        with self.assertRaisesRegex(ValueError, "training budget"):
            validate_run_records(records, assets, SEEDS)

    def test_incomplete_seed_registry_is_rejected(self):
        records, assets = fixture()
        records.pop(("dolma300_h256", 44))
        with self.assertRaisesRegex(ValueError, "Incomplete run registry"):
            validate_run_records(records, assets, SEEDS)

    def test_test_scores_cannot_change_validation_selection(self):
        records, _ = fixture()
        selection = recorded_selection(records)
        self.assertEqual(selection["selected_config_id"], "dolma300_h256")
        altered = copy.deepcopy(records)
        for (config_id, _), run in altered.items():
            run["metrics"]["test_accuracy"] = 1.0 if config_id == "old100_h128" else 0.0
            run["metrics"]["best_checkpoint_test_accuracy"] = run["metrics"]["test_accuracy"]
        self.assertEqual(audit_selection(records, selection, SEEDS), audit_selection(altered, selection, SEEDS))
        selection["selected_config_id"] = "old100_h128"
        with self.assertRaisesRegex(ValueError, "validation-only ranking"):
            audit_selection(altered, selection, SEEDS)

    def test_seed_difference_sd_uses_pairing(self):
        records, _ = fixture()
        _, _, paired, effects = summarize_records(records, SEEDS)
        difference = next(row for row in effects if row["effect"] == "dimension_300_minus_100")
        self.assertAlmostEqual(difference["test_accuracy_difference_pp_mean"], 3.0)
        self.assertAlmostEqual(difference["test_accuracy_difference_pp_std"], 0.0)
        self.assertEqual(len(paired), 12)


if __name__ == "__main__":
    unittest.main()
