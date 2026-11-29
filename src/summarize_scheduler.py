"""Audit fixed learning rates versus warmup/cosine on matched LSTM trajectories."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from summarize_early_stop import (RULE, aggregate, read_csv, replay_early_stopping,
                                  sha256, validate_optimizer_groups, write_csv)
from summarize_depth import parameter_counts


ROOT = Path(__file__).resolve().parents[1]
CONFIGS = {"fixed_lr": "none", "warmup_cosine": "warmup_cosine"}
FIELDS = ("train_accuracy", "train_loss", "val_accuracy", "val_loss", "test_accuracy",
          "test_loss", "test_negation_accuracy", "test_no_negation_accuracy")
FIXED = {"kind": "lstm", "hidden_size": 128, "num_layers": 1, "fc_layers": 1,
         "embedding_dim": 300, "dropout": .5, "pooling": "last", "embedding_source": "glove",
         "trainable_embeddings": True, "embedding_learning_rate": .0003, "learning_rate": .001,
         "regularization": "none", "reg_lambda": 0.0, "max_epochs": 15,
         "early_stopping": False, "primary_endpoint": "final_epoch", "warmup_ratio": .03, "min_lr_ratio": .01}
SHARED = tuple(FIXED) + ("embedding_path", "embedding_sha256", "batch_size", "optimizer",
                        "optimizer_weight_decay", "clip_grad_norm", "vocab_size", "vocab_sha256",
                        "vocab_min_freq", "max_vocab", "max_length", "effective_rows", "data_sha256",
                        "device", "num_threads", "bidirectional", "code_sha256")


def schedule_factor(step, scheduler):
    if not 1 <= step <= 1635:
        raise ValueError("Optimizer update must lie in 1..1635")
    if scheduler == "none":
        return 1.0
    if scheduler != "warmup_cosine":
        raise ValueError("Unknown scheduler")
    return step / 50 if step <= 50 else .01 + .99 * .5 * (1 + math.cos(math.pi * (step - 50) / 1585))


def validate_lr_history(rows, scheduler):
    if len(rows) != 1635 or [int(row["step"]) for row in rows] != list(range(1, 1636)):
        raise ValueError("LR log must contain every optimizer update once, in order")
    for step, row in enumerate(rows, 1):
        expected = schedule_factor(step, scheduler)
        if int(row["epoch"]) != (step - 1) // 109 + 1:
            raise ValueError("LR log epoch/update alignment is incorrect")
        for field, value in (("factor", expected), ("embedding_lr", .0003 * expected), ("encoder_classifier_lr", .001 * expected)):
            if not np.isclose(float(row[field]), value, atol=1e-14, rtol=1e-11):
                raise ValueError(f"Actual optimizer LR differs from the declared schedule at step {step}: {field}")
    return {"updates_checked": 1635, "warmup_updates": 0 if scheduler == "none" else 50,
            "first_embedding_lr": float(rows[0]["embedding_lr"]),
            "first_encoder_classifier_lr": float(rows[0]["encoder_classifier_lr"]),
            "final_embedding_lr": float(rows[-1]["embedding_lr"]),
            "final_encoder_classifier_lr": float(rows[-1]["encoder_classifier_lr"])}


def validate_records(records, seeds, num_layers=1, fc_layers=1):
    if num_layers not in (1, 2) or fc_layers not in (1, 2):
        raise ValueError("Architecture layers must each be 1 or 2")
    fixed = {**FIXED, "num_layers": num_layers, "fc_layers": fc_layers}
    if set(records) != {(name, seed) for name in CONFIGS for seed in seeds}:
        raise ValueError("Incomplete scheduler comparison registry")
    common, lr_audits = None, {}
    for (name, seed), run in records.items():
        config, metrics = run["config"], run["metrics"]
        if config.get("config_id") != name or config.get("seed") != seed or config.get("lr_scheduler") != CONFIGS[name]:
            raise ValueError("Scheduler/run identity mismatch")
        if any(config.get(field) != value for field, value in fixed.items()):
            raise ValueError("Unexpected fixed setting")
        current = {field: config.get(field) for field in SHARED}
        if common is None:
            common = current
        elif current != common:
            raise ValueError("Scheduler comparison changes undeclared model/training settings")
        if not metrics.get("training_complete") or metrics.get("epochs_trained") != 15 or metrics.get("optimizer_steps") != 1635:
            raise ValueError("Each trajectory must complete 15 epochs and 1635 updates")
        if metrics.get("save_every_epoch") is not True or metrics.get("epoch_checkpoint_epochs") != list(range(1, 16)):
            raise ValueError("All 15 epoch checkpoints must be saved")
        if [int(row["epoch"]) for row in run["history"]] != list(range(1, 16)) or [int(row["epoch"]) for row in run["epochs"]] != list(range(1, 16)):
            raise ValueError("Validation/test histories must each contain all 15 ordered epochs")
        for field, key in (("val_accuracy", "final_val_accuracy"), ("val_loss", "final_val_loss")):
            if not np.isclose(float(run["history"][-1][field]), metrics[key], atol=1e-12, rtol=0):
                raise ValueError("Final validation history disagrees with metrics")
        if {int(row["n"]) for row in run["epochs"]} != {1821}:
            raise ValueError("Epoch test curves do not cover the full shared test set")
        for row in run["epochs"]:
            if any(not np.isfinite(float(row[field])) for field in FIELDS[4:]):
                raise ValueError("Non-finite test metric")
            accuracy = float(row["test_accuracy"])
            if not 0 <= accuracy <= 1 or not np.isclose(accuracy * 1821, round(accuracy * 1821), atol=1e-8, rtol=0):
                raise ValueError("Epoch test accuracy does not reconcile to sample counts")
        if metrics.get("test_evaluated"):
            for field in ("test_accuracy", "test_loss"):
                if not np.isclose(float(run["epochs"][-1][field]), metrics[field], atol=1e-10, rtol=0):
                    raise ValueError("Final epoch evaluation differs from legacy final-checkpoint metrics")
        expected_counts = parameter_counts(config["vocab_size"], config["embedding_dim"], config["hidden_size"], num_layers, fc_layers)
        expected_counts["trainable_params"] = expected_counts["total_params"]
        if any(metrics.get(field) != value for field, value in expected_counts.items()):
            raise ValueError("The scheduler comparison changes model parameter counts")
        metadata = metrics.get("embedding_metadata", {})
        if metadata.get("trainable") is not True or metadata.get("source_sha256") != config["embedding_sha256"]:
            raise ValueError("Embedding source or trainability mismatch")
        validate_optimizer_groups(metrics, .0003)
        lr_audits[f"{name}_seed{seed}"] = validate_lr_history(run["lrs"], CONFIGS[name])
        expected_metadata = {"planned_total_steps": 1635, "lr_history_rows": 1635,
                             "warmup_steps": 0 if name == "fixed_lr" else 50,
                             "lr_scheduler": CONFIGS[name], "warmup_ratio": .03, "min_lr_ratio": .01}
        if any(metrics.get(field) != value for field, value in expected_metadata.items()):
            raise ValueError("Scheduler execution metadata differs from the declared schedule")
        for field, step in (("first_optimizer_param_groups", 1), ("final_optimizer_param_groups", 1635)):
            groups = metrics.get(field, [])
            if sum(group["parameter_count"] for group in groups) != metrics["trainable_params"]:
                raise ValueError("Actual optimizer boundary groups have incorrect parameter coverage")
            expected_factor = schedule_factor(step, CONFIGS[name])
            for group in groups:
                peak = .0003 if group["parameter_count"] == metrics["embedding_params"] else .001
                if not np.isclose(group["learning_rate"], peak * expected_factor, atol=1e-14, rtol=1e-11):
                    raise ValueError("Actual first/final optimizer group LR disagrees with its update log")
    for seed in seeds:
        for field in ("initial_embedding_sha256", "initial_encoder_sha256", "initial_classifier_sha256"):
            values = [records[(name, seed)]["metrics"].get(field) for name in CONFIGS]
            if not values[0] or len(set(values)) != 1:
                raise ValueError(f"Scheduler initial model weights differ for seed {seed}: {field}")
    return {"common_settings": common, "runs_verified": len(records), "matching_initial_weights_per_seed": True,
            "saved_epoch_checkpoints_checked": len(records) * 15, "actual_lr_updates_checked": len(records) * 1635,
            "lr_history_audits": lr_audits}


def audit_selection(records, selection, seeds, num_layers=1, fc_layers=1):
    if selection.get("rule") != RULE or selection.get("test_used") is not False or selection.get("seeds") != list(seeds):
        raise ValueError("Selection must use the predeclared validation-only stopping rule")
    decisions = {(row["config_id"], row["seed"]): row for row in selection.get("per_run", [])}
    if set(decisions) != set(records) or len(selection["per_run"]) != len(records):
        raise ValueError("Incomplete or duplicate stopping decisions")
    for key, run in records.items():
        actual, expected = decisions[key], replay_early_stopping(run["history"])
        if (actual.get("num_layers", run["config"].get("num_layers", 1)) != num_layers
                or actual.get("fc_layers", run["config"].get("fc_layers", 1)) != fc_layers):
            raise ValueError("Stopping decision refers to a different architecture")
        if Path(actual.get("run_path", "")).resolve() != run["path"].resolve():
            raise ValueError("Stopping decision refers to the wrong run path")
        for field in ("lr_scheduler", "warmup_ratio", "min_lr_ratio", "embedding_learning_rate"):
            if actual.get(field) != run["config"][field]:
                raise ValueError("Stopping decision refers to the wrong scheduler settings")
        for field in ("selected_epoch", "stop_epoch", "stopped_early"):
            if actual.get(field) != expected[field]:
                raise ValueError("Stopping decision differs from validation-prefix replay")
        for field in ("best_val_accuracy", "best_val_loss"):
            if not np.isclose(actual.get(field, np.nan), expected[field], atol=1e-12, rtol=0):
                raise ValueError("Stopping decision contains incorrect selected validation metrics")
    ranking = [{"config_id": name, "n_runs": len(seeds),
                "selected_val_accuracy_mean": aggregate([decisions[(name, seed)]["best_val_accuracy"] for seed in seeds])["mean"],
                "selected_val_loss_mean": aggregate([decisions[(name, seed)]["best_val_loss"] for seed in seeds])["mean"]} for name in CONFIGS]
    ranking.sort(key=lambda row: (-round(row["selected_val_accuracy_mean"], 12), row["selected_val_loss_mean"], row["config_id"]))
    if len(selection.get("ranking", [])) != len(ranking):
        raise ValueError("Incomplete validation scheduler ranking")
    for actual, expected in zip(selection["ranking"], ranking):
        if actual.get("config_id") != expected["config_id"] or actual.get("n_runs") != expected["n_runs"]:
            raise ValueError("Validation scheduler ranking differs")
        for field in ("selected_val_accuracy_mean", "selected_val_loss_mean"):
            if not np.isclose(actual.get(field, np.nan), expected[field], atol=1e-12, rtol=0):
                raise ValueError("Validation scheduler ranking contains incorrect means")
    if selection.get("selected_config_id") != ranking[0]["config_id"]:
        raise ValueError("Selected scheduler differs from the validation-only ranking")
    return decisions, ranking


def summarize(records, decisions, seeds, num_layers=1, fc_layers=1):
    runs, endpoints, epochs = [], [], []
    for name, scheduler in CONFIGS.items():
        for seed in seeds:
            run, decision = records[(name, seed)], decisions[(name, seed)]
            row = {"config_id": name, "lr_scheduler": scheduler, "seed": seed,
                   "num_layers": num_layers, "fc_layers": fc_layers,
                   **{field: decision[field] for field in ("selected_epoch", "stop_epoch", "stopped_early")},
                   "actual_train_seconds": run["metrics"]["train_seconds"], "executed_training_epochs": 15,
                   "total_params": run["metrics"]["total_params"]}
            for endpoint, epoch in (("fixed15", 15), ("early_stop", decision["selected_epoch"])):
                history, test = run["history"][epoch - 1], run["epochs"][epoch - 1]
                values = {**{field: float(history[field]) for field in FIELDS[:4]}, **{field: float(test[field]) for field in FIELDS[4:]}}
                endpoints.append({"config_id": name, "seed": seed, "num_layers": num_layers, "fc_layers": fc_layers,
                                  "endpoint": endpoint, "checkpoint_epoch": epoch, **values})
                row.update({f"{endpoint}_{field}": value for field, value in {"checkpoint_epoch": epoch, **values}.items()})
            runs.append(row)
            for history, test in zip(run["history"], run["epochs"]):
                epoch = int(history["epoch"])
                epochs.append({"config_id": name, "seed": seed, "epoch": epoch, "n_test": int(test["n"]),
                               "num_layers": num_layers, "fc_layers": fc_layers,
                               "restored_checkpoint": epoch == decision["selected_epoch"],
                               **{field: float(history[field]) for field in FIELDS[:4]}, **{field: float(test[field]) for field in FIELDS[4:]}})
    summaries, endpoint_summary, epoch_summary = [], [], []
    for name, scheduler in CONFIGS.items():
        selected = [row for row in runs if row["config_id"] == name]
        metrics = records[(name, seeds[0])]["metrics"]
        summary = {"config_id": name, "lr_scheduler": scheduler, "n_runs": len(seeds),
                   "num_layers": num_layers, "fc_layers": fc_layers,
                   **{field: metrics[field] for field in ("total_params", "embedding_params", "recurrent_params", "classifier_params", "non_embedding_params", "trainable_params")},
                   "selected_epochs": ";".join(str(row["selected_epoch"]) for row in selected),
                   "stop_epochs": ";".join(str(row["stop_epoch"]) for row in selected)}
        for endpoint in ("fixed15", "early_stop"):
            entry = {"config_id": name, "endpoint": endpoint, "n_runs": len(seeds), "num_layers": num_layers, "fc_layers": fc_layers}
            for field in ("checkpoint_epoch",) + FIELDS:
                for stat, value in aggregate([row[f"{endpoint}_{field}"] for row in selected]).items():
                    entry[f"{field}_{stat}"] = value
                    summary[f"{endpoint}_{field}_{stat}"] = value
            endpoint_summary.append(entry)
        summary.update({f"actual_train_seconds_{stat}": value for stat, value in aggregate([row["actual_train_seconds"] for row in selected]).items()})
        summaries.append(summary)
        for epoch in range(1, 16):
            selected_epochs = [row for row in epochs if row["config_id"] == name and row["epoch"] == epoch]
            entry = {"config_id": name, "epoch": epoch, "n_runs": len(seeds), "n_test_per_run": 1821,
                     "num_layers": num_layers, "fc_layers": fc_layers}
            for field in FIELDS:
                entry.update({f"{field}_{stat}": value for stat, value in aggregate([row[field] for row in selected_epochs]).items()})
            epoch_summary.append(entry)
    by_run = {(row["config_id"], row["seed"]): row for row in runs}
    paired, effects = [], []
    for endpoint in ("fixed15", "early_stop"):
        for seed in seeds:
            a, b = by_run[("fixed_lr", seed)], by_run[("warmup_cosine", seed)]
            row = {"effect": "warmup_cosine_minus_fixed_lr", "endpoint": endpoint, "seed": seed,
                   "num_layers": num_layers, "fc_layers": fc_layers}
            for field, out, scale in (("val_accuracy", "val_accuracy_difference_pp", 100), ("test_accuracy", "test_accuracy_difference_pp", 100),
                                       ("val_loss", "val_loss_difference", 1), ("test_loss", "test_loss_difference", 1)):
                row[out] = scale * (b[f"{endpoint}_{field}"] - a[f"{endpoint}_{field}"])
            paired.append(row)
        selected = [row for row in paired if row["endpoint"] == endpoint]
        row = {"effect": "warmup_cosine_minus_fixed_lr", "endpoint": endpoint, "n_paired_seeds": len(seeds),
               "num_layers": num_layers, "fc_layers": fc_layers}
        for field in ("val_accuracy_difference_pp", "test_accuracy_difference_pp", "val_loss_difference", "test_loss_difference"):
            row.update({f"{field}_{stat}": value for stat, value in aggregate([r[field] for r in selected]).items()})
        effects.append(row)
    return {"runs": runs, "summary": summaries, "endpoint_runs": endpoints, "endpoint_summary": endpoint_summary,
            "epoch_runs": epochs, "epoch_summary": epoch_summary, "paired_seed_effects": paired, "effects": effects}


def load_records(output, seeds, num_layers=1, fc_layers=1):
    records, hashes = {}, {}
    for name in CONFIGS:
        for seed in seeds:
            folder = output / "runs" / f"{name}_seed{seed}"
            names = ("config.json", "metrics.json", "history.csv", "epoch_test_metrics.csv", "lr_history.csv")
            if any(not (folder / filename).is_file() for filename in names):
                raise ValueError(f"Incomplete evaluated scheduler run: {folder}")
            if any(not (folder / f"checkpoint_epoch_{epoch:02d}.pt").is_file() for epoch in range(1, 16)):
                raise ValueError("Missing epoch checkpoint")
            records[(name, seed)] = {"path": folder.resolve(), "config": json.loads((folder / "config.json").read_text()),
                                     "metrics": json.loads((folder / "metrics.json").read_text()), "history": read_csv(folder / "history.csv"),
                                     "epochs": read_csv(folder / "epoch_test_metrics.csv"), "lrs": read_csv(folder / "lr_history.csv")}
            hashes[f"{name}_seed{seed}"] = {filename: sha256(folder / filename) for filename in names}
    verification = validate_records(records, seeds, num_layers, fc_layers)
    common = verification["common_settings"]
    if sha256(Path(common["embedding_path"])) != common["embedding_sha256"]:
        raise ValueError("GloVe source changed after training")
    for split, expected in common["data_sha256"].items():
        if sha256(ROOT / "data" / f"{split}.csv") != expected:
            raise ValueError(f"Data changed after training: {split}")
    baseline = json.loads((output / "baseline_reproduction.json").read_text())
    if baseline.get("all_exactly_reproduced") is not True:
        raise ValueError("The fixed-LR baseline did not reproduce the previous control exactly")
    verification["baseline_reproduction"] = baseline
    protocol = json.loads((output / "protocol.json").read_text())
    environment = json.loads((output / "experiment.json").read_text()).get("environment", {})
    if not str(common["device"]).startswith("cuda") or not environment.get("device_name"):
        raise ValueError("CUDA hardware metadata is missing")
    verification["hardware"] = {"environment": environment, "execution": protocol.get("execution")}
    selection = json.loads((output / "selection.json").read_text())
    decisions, ranking = audit_selection(records, selection, seeds, num_layers, fc_layers)
    verification["validation_only_ranking_verified"] = ranking
    audit_path = output / "independent_audit.json"
    if audit_path.is_file():
        independent = json.loads(audit_path.read_text())
        main_passed = independent.get("passed") if "passed" in independent else independent.get("status") == "passed"
        if main_passed is not True:
            raise ValueError("Independent checkpoint/prediction audit did not pass")
        verification["independent_audit"] = independent
    return records, protocol, selection, verification, decisions, hashes


def make_figures(records, decisions, output, seeds, num_layers=1, fc_layers=1):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    colors = {"fixed_lr": "#999999", "warmup_cosine": "#4477AA"}
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), layout="constrained")
    for ax, field, title in ((axes[0], "encoder_classifier_lr", "Encoder + classifier"), (axes[1], "embedding_lr", "Embedding")):
        for name in CONFIGS:
            rows = records[(name, seeds[0])]["lrs"]
            ax.plot([int(row["step"]) for row in rows], [float(row[field]) for row in rows], color=colors[name], label=name.replace("_", " "), linewidth=2)
        peak = .001 if field == "encoder_classifier_lr" else .0003
        floor = peak * .01
        ax.axvline(50, color="#777777", linestyle="--", linewidth=.8)
        ax.scatter([50, 1635], [peak, floor], color=colors["warmup_cosine"], s=24, zorder=4)
        ax.annotate("Warmup ends (50)", xy=(50, peak), xytext=(210, peak * .77),
                    arrowprops={"arrowstyle": "-", "color": "#777777", "linewidth": .8}, fontsize=9)
        ax.annotate(f"Floor {floor:g}", xy=(1635, floor), xytext=(1030, peak * .13),
                    arrowprops={"arrowstyle": "-", "color": "#777777", "linewidth": .8}, fontsize=9)
        ax.set(title=title, xlabel="Optimizer update", ylabel="Actual learning rate")
        ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
        ax.grid(axis="y", alpha=.15)
    axes[0].legend(frameon=False)
    fig.suptitle(f"Actual optimizer learning rates | {num_layers} LSTM / {fc_layers} FC\n50-update warmup, cosine floor at update 1635", fontsize=13)
    for extension in ("png", "pdf"):
        fig.savefig(figures / f"lr_schedule.{extension}", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharey="row", layout="constrained")
    split_colors = {"train": "#228833", "val": "#4477AA", "test": "#AA3377"}
    for column, name in enumerate(CONFIGS):
        selected = [decisions[(name, seed)]["selected_epoch"] for seed in seeds]
        stopped = [decisions[(name, seed)]["stop_epoch"] for seed in seeds]
        for row_index, suffix, scale in ((0, "accuracy", 100), (1, "loss", 1)):
            ax = axes[row_index, column]
            for split in ("train", "val", "test"):
                values = np.array([[float(row[f"{split}_{suffix}"]) * scale for row in (records[(name, seed)]["epochs"] if split == "test" else records[(name, seed)]["history"])] for seed in seeds])
                mean, sd = values.mean(axis=0), values.std(axis=0, ddof=1)
                ax.plot(range(1, 16), mean, color=split_colors[split], label=split.title(), linewidth=2, linestyle=":" if split == "test" else "-")
                ax.fill_between(range(1, 16), mean - sd, mean + sd, color=split_colors[split], alpha=.1)
            for seed, epoch in zip(seeds, selected):
                ax.scatter(epoch, float(records[(name, seed)]["history"][epoch - 1][f"val_{suffix}"]) * scale, facecolors="white", edgecolors=split_colors["val"], s=35, zorder=4)
            ax.set(xlabel="Epoch", xticks=(1, 5, 10, 15))
            if column == 0:
                ax.set_ylabel("Accuracy (%)" if scale == 100 else "BCE")
            if row_index == 0:
                ax.set_title(f"{name.replace('_', ' ')}\nRestored {selected}; stopped {stopped}", fontsize=11)
            ax.grid(axis="y", alpha=.15)
    axes[0, 0].legend(frameon=False)
    fig.suptitle(f"{num_layers} LSTM / {fc_layers} FC | means ± sample SD across three seeds\nOpen circles: validation-BCE restored checkpoints; all 15 epochs actually trained", fontsize=13)
    for extension in ("png", "pdf"):
        fig.savefig(figures / f"epoch_curves.{extension}", dpi=180)
    plt.close(fig)


def compare_shallow(records, decisions, shallow_dir, seeds, num_layers=1, fc_layers=1):
    """Supplementary architecture contrast; never contributes to scheduler selection."""
    if (num_layers, fc_layers) == (1, 1):
        return {"status": "not_applicable", "reason": "Current study is already the shallow architecture"}
    if not shallow_dir.is_dir():
        return {"status": "unavailable", "shallow_dir": str(shallow_dir)}
    shallow, _, _, shallow_audit, shallow_decisions, hashes = load_records(shallow_dir, seeds, 1, 1)
    shared_fields = [field for field in SHARED if field not in {"num_layers", "fc_layers"}]
    for seed in seeds:
        deep, control = records[("warmup_cosine", seed)], shallow[("warmup_cosine", seed)]
        if any(deep["config"].get(field) != control["config"].get(field) for field in shared_fields):
            raise ValueError("Shallow supplementary comparison changes settings beyond architecture")
        if deep["metrics"]["initial_embedding_sha256"] != control["metrics"]["initial_embedding_sha256"]:
            raise ValueError("Shallow/deeper comparison does not share initial embeddings")
    paired, effects = [], []
    for endpoint in ("fixed15", "early_stop"):
        for seed in seeds:
            key = ("warmup_cosine", seed)
            row = {"effect": "current_warmup_cosine_minus_shallow_warmup_cosine", "endpoint": endpoint, "seed": seed,
                   "num_layers": num_layers, "fc_layers": fc_layers, "shallow_num_layers": 1, "shallow_fc_layers": 1}
            selected_metrics = []
            for run_set, selected in ((shallow, shallow_decisions), (records, decisions)):
                run = run_set[key]
                epoch = 15 if endpoint == "fixed15" else selected[key]["selected_epoch"]
                history, test = run["history"][epoch - 1], run["epochs"][epoch - 1]
                selected_metrics.append({"val_accuracy": float(history["val_accuracy"]), "val_loss": float(history["val_loss"]),
                                         "test_accuracy": float(test["test_accuracy"]), "test_loss": float(test["test_loss"])})
            control, treatment = selected_metrics
            for field, out, scale in (("val_accuracy", "val_accuracy_difference_pp", 100), ("test_accuracy", "test_accuracy_difference_pp", 100),
                                       ("val_loss", "val_loss_difference", 1), ("test_loss", "test_loss_difference", 1)):
                row[out] = scale * (treatment[field] - control[field])
                row[f"shallow_{field}"] = control[field]
                row[f"current_{field}"] = treatment[field]
            paired.append(row)
        selected = [row for row in paired if row["endpoint"] == endpoint]
        row = {"effect": "current_warmup_cosine_minus_shallow_warmup_cosine", "endpoint": endpoint, "n_paired_seeds": len(seeds),
               "num_layers": num_layers, "fc_layers": fc_layers, "shallow_num_layers": 1, "shallow_fc_layers": 1}
        for field in ("val_accuracy_difference_pp", "test_accuracy_difference_pp", "val_loss_difference", "test_loss_difference",
                      "shallow_val_accuracy", "shallow_val_loss", "shallow_test_accuracy", "shallow_test_loss",
                      "current_val_accuracy", "current_val_loss", "current_test_accuracy", "current_test_loss"):
            row.update({f"{field}_{stat}": value for stat, value in aggregate([entry[field] for entry in selected]).items()})
        effects.append(row)
    return {"status": "compared", "participates_in_selection": False, "shallow_dir": str(shallow_dir),
            "matching_initial_embeddings_per_seed": True, "shallow_source_sha256": hashes,
            "shallow_hardware": shallow_audit["hardware"], "paired_seed_effects": paired, "effects": effects}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/warmup_cosine")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--num-layers", type=int, choices=(1, 2), default=1)
    parser.add_argument("--fc-layers", type=int, choices=(1, 2), default=1)
    parser.add_argument("--shallow-dir", type=Path, default=ROOT / "results/warmup_cosine")
    args = parser.parse_args()
    if len(args.seeds) != 3 or len(set(args.seeds)) != 3:
        parser.error("Declare exactly three distinct seeds")
    output, seeds = args.output_dir.resolve(), tuple(args.seeds)
    records, protocol, selection, verification, decisions, hashes = load_records(output, seeds, args.num_layers, args.fc_layers)
    tables = summarize(records, decisions, seeds, args.num_layers, args.fc_layers)
    shallow_comparison = compare_shallow(records, decisions, args.shallow_dir.resolve(), seeds, args.num_layers, args.fc_layers)
    for name, rows in tables.items():
        write_csv(output / f"{name}.csv", rows)
    if shallow_comparison["status"] == "compared":
        write_csv(output / "shallow_paired_seed_effects.csv", shallow_comparison["paired_seed_effects"])
        write_csv(output / "shallow_effects.csv", shallow_comparison["effects"])
    report = {"study": "Fixed LR versus warmup/cosine with matched GloVe LSTM", "seeds": list(seeds),
              "architecture": {"num_layers": args.num_layers, "fc_layers": args.fc_layers, "hidden_size": 128},
              "primary_policy": "Validation-BCE patience-3 stopping replay", "comparison_endpoint": "Epoch 15",
              "schedule": {"updates": 1635, "warmup_updates": 50, "peak_encoder_classifier_lr": .001, "peak_embedding_lr": .0003,
                           "minimum_encoder_classifier_lr": .00001, "minimum_embedding_lr": .000003},
              "selection": selection, "verification": verification, "summary": tables["summary"], "effects": tables["effects"],
              "shallow_comparison": shallow_comparison,
              "protocol": protocol, "run_source_sha256": hashes,
              "limitations": ["Six newly trained runs; three seeds and a repeatedly reused test set provide exploratory descriptive evidence.",
                              "All 15 epochs were trained for diagnostic curves; stopping was replayed from the validation prefix, without actual compute savings.",
                              "The scheduler uses the fixed maximum-budget horizon of 1635 updates; replay does not retune the horizon to the stopping time.",
                              "Warmup and cosine decay change together in one scheduler condition; this comparison does not isolate their separate contributions.",
                              "The optional shallow-architecture comparison is supplementary and never participates in current scheduler selection.",
                              "Test curves never select epochs or scheduler; sample SD describes training-seed variability rather than confidence intervals."]}
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    make_figures(records, decisions, output, seeds, args.num_layers, args.fc_layers)
    print(json.dumps({"output": str(output), "selected_config_id": selection["selected_config_id"], "summary": tables["summary"], "effects": tables["effects"]}, indent=2))


if __name__ == "__main__":
    main()
