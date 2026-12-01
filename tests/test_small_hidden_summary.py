"""Check model-size accounting and reused-control validity for smaller widths."""

import copy
from pathlib import Path
import sys
import unittest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from summarize_small_hidden import (RATE, WIDTHS, audit_selection, expected_parameters,
                                    replay_early_stopping, summarize, validate_records)
from test_early_stop_summary import fixture as lr_fixture


SEEDS = (42, 43, 44)


def fixture():
    original = lr_fixture()
    records = {}
    for name, width in WIDTHS.items():
        for seed in SEEDS:
            run = copy.deepcopy(original[("emb_lr_3e-4", seed)])
            config, metrics = run["config"], run["metrics"]
            config.update({"config_id": "emb_lr_3e-4" if width == 128 else name,
                           "hidden_size": width, "vocab_size": 7142,
                           "code_sha256": {"train_neural.py": "shared-trainer", "neural.py": "shared-model"}})
            counts = expected_parameters(7142, 300, width)
            metrics.update({**counts, "trainable_params": counts["total_params"],
                            "embedding_trainable_params": counts["embedding_params"],
                            "initial_encoder_sha256": f"different-width-{width}-seed-{seed}"})
            metrics["optimizer_param_groups"] = [
                {"name": "embedding", "learning_rate": RATE, "parameter_count": counts["embedding_params"]},
                {"name": "encoder_classifier", "learning_rate": .001, "parameter_count": counts["non_embedding_params"]}]
            run["path"] = Path(f"/tmp/{name}_seed{seed}")
            records[(name, seed)] = run
    return records


def selection_fixture(records):
    per_run = [{"config_id": name, "seed": seed, "run_path": str(run["path"]),
                "hidden_size": WIDTHS[name], "embedding_learning_rate": RATE,
                **replay_early_stopping(run["history"])} for (name, seed), run in records.items()]
    ranking = [{"config_id": name, "hidden_size": width, "n_runs": 3,
                "selected_val_accuracy_mean": .8, "selected_val_loss_mean": .4,
                "non_embedding_params": records[(name, 42)]["metrics"]["non_embedding_params"],
                "total_params": records[(name, 42)]["metrics"]["total_params"]} for name, width in WIDTHS.items()]
    ranking.sort(key=lambda row: row["non_embedding_params"])
    from summarize_early_stop import RULE
    return {"rule": RULE, "test_used": False, "seeds": list(SEEDS), "per_run": per_run,
            "ranking": ranking, "selected_config_id": "hidden32"}


class SmallHiddenSummaryTests(unittest.TestCase):
    def test_parameter_counts_match_independent_model_totals(self):
        expected = {32: (2185385, 42785), 64: (2236361, 93761), 128: (2362889, 220289)}
        for width, (total, non_embedding) in expected.items():
            actual = expected_parameters(7142, 300, width)
            self.assertEqual(actual["embedding_params"], 2142600)
            self.assertEqual((actual["total_params"], actual["non_embedding_params"]), (total, non_embedding))

    def test_width_changes_allow_different_encoders_but_identical_embeddings(self):
        audit = validate_records(fixture(), SEEDS)
        self.assertEqual(audit["new_training_runs"], 6)
        self.assertEqual(audit["reused_control_runs"], 3)

    def test_changed_initial_embeddings_are_rejected(self):
        records = fixture()
        records[("hidden32", 43)]["metrics"]["initial_embedding_sha256"] = "changed"
        with self.assertRaisesRegex(ValueError, "share initial embedding weights"):
            validate_records(records, SEEDS)

    def test_parameter_count_error_is_rejected(self):
        records = fixture()
        records[("hidden64", 42)]["metrics"]["total_params"] += 1
        with self.assertRaisesRegex(ValueError, "parameter count"):
            validate_records(records, SEEDS)

    def test_reused_control_run_path_must_match(self):
        records = fixture()
        selection = selection_fixture(records)
        selection["per_run"][-1]["run_path"] = "/tmp/wrong-control"
        with self.assertRaisesRegex(ValueError, "actual run path"):
            audit_selection(records, selection, SEEDS)

    def test_test_scores_cannot_select_a_width(self):
        records = fixture()
        selection = selection_fixture(records)
        expected = audit_selection(records, selection, SEEDS)
        for (name, _), run in records.items():
            for row in run["epochs"]:
                row["test_accuracy"] = 1 if name == "hidden128" else 0
                row["test_loss"] = 0 if name == "hidden128" else 100
        self.assertEqual(expected, audit_selection(records, selection, SEEDS))

    def test_total_savings_are_distinguished_from_encoder_savings(self):
        records = fixture()
        decisions, _ = audit_selection(records, selection_fixture(records), SEEDS)
        tables = summarize(records, decisions, SEEDS)
        small = next(row for row in tables["summary"] if row["hidden_size"] == 32)
        self.assertAlmostEqual(small["total_parameter_reduction_fraction"], 177504 / 2362889)
        self.assertAlmostEqual(small["non_embedding_reduction_fraction"], 177504 / 220289)
        self.assertGreater(small["embedding_fraction_of_total"], .98)
        self.assertEqual(len(tables["epoch_runs"]), 135)
        self.assertEqual(len(tables["epoch_summary"]), 45)


if __name__ == "__main__":
    unittest.main()
