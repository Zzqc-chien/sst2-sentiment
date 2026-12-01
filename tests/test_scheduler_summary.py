"""Focused checks for the actual-update LR schedule and paired scheduler report."""

import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from summarize_scheduler import (CONFIGS, FIXED, audit_selection, schedule_factor, summarize,
                                  parameter_counts, validate_lr_history, validate_records)
from summarize_early_stop import RULE
from test_depth_summary import fixture as depth_fixture


SEEDS = (42, 43, 44)


def fixture():
    previous, records = depth_fixture(), {}
    for name, scheduler in CONFIGS.items():
        for seed in SEEDS:
            run = copy.deepcopy(previous[("lstm1_fc1", seed)])
            config, metrics = run["config"], run["metrics"]
            config.update({**FIXED, "config_id": name, "lr_scheduler": scheduler})
            run["path"] = Path(f"/tmp/{name}_seed{seed}")
            run["lrs"] = [{"step": step, "epoch": (step - 1) // 109 + 1,
                           "factor": schedule_factor(step, scheduler),
                           "embedding_lr": .0003 * schedule_factor(step, scheduler),
                           "encoder_classifier_lr": .001 * schedule_factor(step, scheduler)} for step in range(1, 1636)]
            metrics.update({"planned_total_steps": 1635, "lr_history_rows": 1635,
                            "warmup_steps": 0 if scheduler == "none" else 50,
                            "lr_scheduler": scheduler, "warmup_ratio": .03, "min_lr_ratio": .01})
            for field, step in (("first_optimizer_param_groups", 1), ("final_optimizer_param_groups", 1635)):
                groups = copy.deepcopy(metrics["optimizer_param_groups"])
                for group in groups:
                    group["learning_rate"] *= schedule_factor(step, scheduler)
                metrics[field] = groups
            if name == "warmup_cosine":
                for row in run["epochs"]:
                    row["test_accuracy"] += 10 / 1821
            records[(name, seed)] = run
    return records


def selection_fixture(records):
    from summarize_early_stop import replay_early_stopping
    per_run = [{"config_id": name, "seed": seed, "run_path": str(run["path"]),
                **{field: run["config"][field] for field in ("lr_scheduler", "warmup_ratio", "min_lr_ratio", "embedding_learning_rate")},
                **replay_early_stopping(run["history"])} for (name, seed), run in records.items()]
    ranking = [{"config_id": name, "n_runs": 3, "selected_val_accuracy_mean": .8,
                "selected_val_loss_mean": .4} for name in CONFIGS]
    return {"rule": RULE, "test_used": False, "seeds": list(SEEDS), "per_run": per_run,
            "ranking": ranking, "selected_config_id": "fixed_lr"}


def deep_fixture():
    records = fixture()
    counts = parameter_counts(7142, 300, 128, 2, 2)
    for run in records.values():
        run["config"].update({"num_layers": 2, "fc_layers": 2})
        run["metrics"].update({**counts, "trainable_params": counts["total_params"],
                               "embedding_trainable_params": counts["embedding_params"]})
        for field in ("optimizer_param_groups", "first_optimizer_param_groups", "final_optimizer_param_groups"):
            for group in run["metrics"][field]:
                group["parameter_count"] = counts["embedding_params"] if group["name"] == "embedding" else counts["non_embedding_params"]
    return records


class SchedulerSummaryTests(unittest.TestCase):
    def test_schedule_update_boundaries_and_exact_floors(self):
        self.assertEqual(schedule_factor(1, "warmup_cosine"), .02)
        self.assertEqual(schedule_factor(50, "warmup_cosine"), 1)
        self.assertLess(schedule_factor(51, "warmup_cosine"), 1)
        self.assertEqual(schedule_factor(1635, "warmup_cosine"), .01)
        self.assertAlmostEqual(.001 * schedule_factor(1635, "warmup_cosine"), 1e-5)
        self.assertAlmostEqual(.0003 * schedule_factor(1635, "warmup_cosine"), 3e-6)
        self.assertEqual(schedule_factor(1635, "none"), 1)

    def test_actual_update_log_rejects_shifted_first_step(self):
        rows = fixture()[("warmup_cosine", 42)]["lrs"]
        rows[0]["factor"] = 0
        with self.assertRaisesRegex(ValueError, "step 1"):
            validate_lr_history(rows, "warmup_cosine")

    def test_valid_trajectories_and_actual_final_group_metadata(self):
        records = fixture()
        self.assertEqual(validate_records(records, SEEDS)["actual_lr_updates_checked"], 9810)
        records[("warmup_cosine", 43)]["metrics"]["final_optimizer_param_groups"][1]["learning_rate"] = .001
        with self.assertRaisesRegex(ValueError, "first/final optimizer group"):
            validate_records(records, SEEDS)

    def test_test_curves_cannot_select_scheduler_or_epoch(self):
        records = fixture()
        selection = selection_fixture(records)
        expected = audit_selection(records, selection, SEEDS)
        for (name, _), run in records.items():
            for row in run["epochs"]:
                row["test_accuracy"] = 1 if name == "warmup_cosine" and row["epoch"] == 15 else 0
        self.assertEqual(expected, audit_selection(records, selection, SEEDS))
        selection["selected_config_id"] = "warmup_cosine"
        with self.assertRaisesRegex(ValueError, "validation-only ranking"):
            audit_selection(records, selection, SEEDS)

    def test_seed_paired_effects_and_epoch_table_sizes(self):
        records = fixture()
        decisions, _ = audit_selection(records, selection_fixture(records), SEEDS)
        tables = summarize(records, decisions, SEEDS)
        for row in tables["effects"]:
            self.assertAlmostEqual(row["test_accuracy_difference_pp_mean"], 100 * 10 / 1821)
            self.assertAlmostEqual(row["test_accuracy_difference_pp_std"], 0)
        self.assertEqual(len(tables["epoch_runs"]), 90)
        self.assertEqual(len(tables["epoch_summary"]), 30)

    def test_deep_architecture_requires_explicit_matching_parameters(self):
        records = deep_fixture()
        actual = validate_records(records, SEEDS, num_layers=2, fc_layers=2)
        self.assertEqual(actual["common_settings"]["num_layers"], 2)
        counts = parameter_counts(7142, 300, 128, 2, 2)
        self.assertEqual(counts["recurrent_params"], 352256)
        self.assertEqual(counts["classifier_params"], 16641)
        self.assertEqual(counts["non_embedding_params"], 368897)
        self.assertEqual(counts["total_params"], 2511497)
        with self.assertRaisesRegex(ValueError, "Unexpected fixed setting"):
            validate_records(records, SEEDS)
        self.assertEqual((FIXED["num_layers"], FIXED["fc_layers"]), (1, 1))

    def test_deep_summary_preserves_architecture_identity(self):
        records = deep_fixture()
        selection = selection_fixture(records)
        decisions, _ = audit_selection(records, selection, SEEDS, num_layers=2, fc_layers=2)
        tables = summarize(records, decisions, SEEDS, num_layers=2, fc_layers=2)
        self.assertTrue(all(row["num_layers"] == 2 and row["fc_layers"] == 2 and row["total_params"] == 2511497
                            for row in tables["summary"]))
        self.assertTrue(all(row["num_layers"] == 2 and row["fc_layers"] == 2 for row in tables["effects"]))
        selection["per_run"][0]["num_layers"] = 1
        with self.assertRaisesRegex(ValueError, "different architecture"):
            audit_selection(records, selection, SEEDS, num_layers=2, fc_layers=2)


if __name__ == "__main__":
    unittest.main()
