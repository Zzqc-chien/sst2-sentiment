"""Audit validation-BCE stopping replay and embedding-LR trajectories.

The full 15 epochs were executed to obtain diagnostic train/validation/test
curves. Early stopping is replayed from validation history only; reported
restored checkpoints must precede their recorded stopping time.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RATES = {"emb_lr_1e-3": .001, "emb_lr_3e-4": .0003, "emb_lr_1e-4": .0001}
RULE = {"monitor": "val_loss", "patience": 3, "min_delta": 0.0, "restore_best": True}
FIXED = {"kind": "lstm", "hidden_size": 128, "embedding_dim": 300, "dropout": .5,
         "pooling": "last", "embedding_source": "glove", "trainable_embeddings": True,
         "regularization": "none", "reg_lambda": 0.0, "learning_rate": .001,
         "max_epochs": 15, "early_stopping": False, "primary_endpoint": "final_epoch"}
SHARED = tuple(FIXED) + ("embedding_path", "embedding_sha256", "batch_size", "optimizer",
                        "optimizer_weight_decay", "clip_grad_norm", "vocab_size", "vocab_sha256",
                        "vocab_min_freq", "max_vocab", "max_length", "effective_rows", "data_sha256",
                        "device", "num_threads", "num_layers", "bidirectional")


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    fields = list(dict.fromkeys(field for row in rows for field in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def aggregate(values):
    return {"mean": statistics.mean(values), "std": statistics.stdev(values) if len(values) > 1 else 0.0}


def replay_early_stopping(history, patience=3, min_delta=0.0):
    """Strict validation-BCE improvement; equal losses retain the earlier epoch."""
    if patience < 1 or min_delta < 0 or not history:
        raise ValueError("Invalid stopping rule or empty validation history")
    best_loss, best_row, stale = float("inf"), None, 0
    stop_epoch = None
    for row in history:
        epoch, loss = int(row["epoch"]), float(row["val_loss"])
        if not np.isfinite(loss):
            raise ValueError("Non-finite validation BCE")
        if loss < best_loss - min_delta:
            best_loss, best_row, stale = loss, row, 0
        else:
            stale += 1
        stop_epoch = epoch
        if stale >= patience:
            break
    return {"selected_epoch": int(best_row["epoch"]), "stop_epoch": stop_epoch,
            "best_val_loss": best_loss, "best_val_accuracy": float(best_row["val_accuracy"]),
            "stopped_early": stop_epoch < int(history[-1]["epoch"])}


def validate_optimizer_groups(metrics, embedding_rate):
    groups = metrics.get("optimizer_param_groups", [])
    if not groups or sum(group["parameter_count"] for group in groups) != metrics["trainable_params"]:
        raise ValueError("Optimizer groups do not cover the trainable model exactly")
    if metrics.get("learning_rate") != .001 or metrics.get("embedding_learning_rate") != embedding_rate:
        raise ValueError("Recorded effective learning rates differ from the declared rates")
    if embedding_rate == .001:
        if len(groups) != 1 or groups[0]["learning_rate"] != .001:
            raise ValueError("Equal learning rates must retain the legacy single optimizer group")
    else:
        embedding = [group for group in groups if group["parameter_count"] == metrics["embedding_trainable_params"]]
        if len(embedding) != 1 or embedding[0]["learning_rate"] != embedding_rate:
            raise ValueError("Embedding optimizer group has the wrong learning rate or parameter count")
        others = [group for group in groups if group is not embedding[0]]
        if not others or sum(group["parameter_count"] for group in others) != metrics["non_embedding_params"] or any(group["learning_rate"] != .001 for group in others):
            raise ValueError("Encoder/classifier optimizer groups must retain the base learning rate")


def validate_records(records, seeds):
    if set(records) != {(config_id, seed) for config_id in RATES for seed in seeds}:
        raise ValueError("Incomplete or unexpected experiment registry")
    common = None
    for (config_id, seed), run in records.items():
        config, metrics, history, epochs = run["config"], run["metrics"], run["history"], run["epochs"]
        if config.get("config_id") != config_id or config.get("seed") != seed:
            raise ValueError("Run identity mismatch")
        for field, expected in FIXED.items():
            if config.get(field) != expected:
                raise ValueError(f"Unexpected fixed setting: {field}")
        if config.get("embedding_learning_rate") != RATES[config_id]:
            raise ValueError("Configured embedding learning rate differs from the experiment condition")
        current = {field: config.get(field) for field in SHARED}
        if common is None:
            common = current
        elif common != current:
            raise ValueError("The LR comparison changes settings beyond embedding learning rate")
        if not metrics.get("training_complete") or metrics.get("epochs_trained") != 15 or metrics.get("optimizer_steps") != 1635:
            raise ValueError("Each diagnostic trajectory must complete 15 epochs and 1,635 updates")
        if metrics.get("save_every_epoch") is not True or metrics.get("epoch_checkpoint_epochs") != list(range(1, 16)):
            raise ValueError("All 15 epoch checkpoints must be recorded")
        if [int(row["epoch"]) for row in history] != list(range(1, 16)) or [int(row["epoch"]) for row in epochs] != list(range(1, 16)):
            raise ValueError("Epoch histories and test curves must each contain all 15 ordered epochs")
        for field in ("val_loss", "val_accuracy"):
            metric = "final_val_loss" if field == "val_loss" else "final_val_accuracy"
            if not np.isclose(float(history[-1][field]), metrics[metric], atol=1e-12, rtol=0):
                raise ValueError("Final training metrics differ from the saved history")
        sample_counts = {int(row["n"]) for row in epochs}
        if sample_counts != {1821}:
            raise ValueError("Epoch test curves have inconsistent or incomplete sample counts")
        for row in epochs:
            for field in ("test_loss", "test_accuracy", "test_negation_accuracy", "test_no_negation_accuracy"):
                if not np.isfinite(float(row[field])):
                    raise ValueError("Epoch test curve contains a non-finite metric")
            accuracy = float(row["test_accuracy"])
            if not 0 <= accuracy <= 1 or not np.isclose(accuracy * int(row["n"]), round(accuracy * int(row["n"])), atol=1e-8, rtol=0):
                raise ValueError("Epoch test accuracy does not reconcile to an integer sample count")
        if metrics.get("test_evaluated"):
            for field in ("test_loss", "test_accuracy"):
                if not np.isclose(float(epochs[-1][field]), metrics[field], atol=1e-10, rtol=0):
                    raise ValueError("Legacy final-checkpoint evaluation differs from the per-epoch evaluator")
        if metrics.get("trainable_params") != metrics.get("total_params") or metrics.get("embedding_metadata", {}).get("trainable") is not True:
            raise ValueError("All embeddings and model parameters must remain trainable")
        if metrics["embedding_metadata"].get("source_sha256") != config["embedding_sha256"]:
            raise ValueError("Loaded vector source differs from the declared source")
        validate_optimizer_groups(metrics, RATES[config_id])
    for seed in seeds:
        for field in ("initial_embedding_sha256", "initial_encoder_sha256", "initial_classifier_sha256"):
            values = [records[(config_id, seed)]["metrics"].get(field) for config_id in RATES]
            if not values[0] or len(set(values)) != 1:
                raise ValueError(f"LR comparisons have mismatched initialization: {field}, seed {seed}")
    return {"common_settings": common, "runs_verified": len(records),
            "matching_initial_weights_per_seed": True, "epoch_checkpoints_verified": len(records) * 15,
            "effective_optimizer_groups_verified": True}


def audit_selection(records, selection, seeds):
    if selection.get("rule") != RULE or selection.get("test_used") is not False or selection.get("seeds") != list(seeds):
        raise ValueError("Selection does not use the declared validation-only stopping rule and seeds")
    decisions = {(row["config_id"], row["seed"]): row for row in selection.get("per_run", [])}
    if set(decisions) != set(records) or len(selection["per_run"]) != len(records):
        raise ValueError("Per-run stopping decisions are incomplete or duplicated")
    for key, run in records.items():
        replay = replay_early_stopping(run["history"])
        actual = decisions[key]
        for field in ("selected_epoch", "stop_epoch", "stopped_early"):
            if actual.get(field) != replay[field]:
                raise ValueError(f"Recorded stopping decision differs from validation replay: {field}")
        for field in ("best_val_loss", "best_val_accuracy"):
            if not np.isclose(actual.get(field, np.nan), replay[field], atol=1e-12, rtol=0):
                raise ValueError(f"Recorded selected validation metric differs from replay: {field}")
        if actual.get("embedding_learning_rate") != RATES[key[0]]:
            raise ValueError("Stopping decision refers to the wrong embedding learning rate")
    ranking = []
    for config_id in RATES:
        selected = [decisions[(config_id, seed)] for seed in seeds]
        ranking.append({"config_id": config_id, "n_runs": len(seeds),
                        "selected_val_loss_mean": statistics.mean(row["best_val_loss"] for row in selected),
                        "selected_val_accuracy_mean": statistics.mean(row["best_val_accuracy"] for row in selected)})
    ranking.sort(key=lambda row: (-round(row["selected_val_accuracy_mean"], 12), row["selected_val_loss_mean"], row["config_id"]))
    if len(selection.get("ranking", [])) != len(ranking):
        raise ValueError("Across-LR validation ranking is incomplete")
    for actual, expected in zip(selection["ranking"], ranking):
        if actual.get("config_id") != expected["config_id"] or actual.get("n_runs") != expected["n_runs"]:
            raise ValueError("Across-LR ranking does not follow selected validation accuracy/BCE")
        for field in ("selected_val_loss_mean", "selected_val_accuracy_mean"):
            if not np.isclose(actual.get(field, np.nan), expected[field], atol=1e-12, rtol=0):
                raise ValueError("Across-LR validation ranking contains incorrect means")
    if selection.get("selected_config_id") != ranking[0]["config_id"]:
        raise ValueError("Selected embedding learning rate differs from validation-only ranking")
    return decisions, ranking


def summarize(records, decisions, seeds):
    runs, endpoint_runs = [], []
    for config_id, rate in RATES.items():
        for seed in seeds:
            key = (config_id, seed)
            run, decision = records[key], decisions[key]
            row = {"config_id": config_id, "seed": seed, "embedding_learning_rate": rate,
                   **{field: decision[field] for field in ("selected_epoch", "stop_epoch", "stopped_early")},
                   "executed_training_epochs": 15, "actual_train_seconds": run["metrics"]["train_seconds"]}
            for endpoint, epoch in (("fixed15", 15), ("early_stop", decision["selected_epoch"])):
                history, test = run["history"][epoch - 1], run["epochs"][epoch - 1]
                endpoint_row = {"config_id": config_id, "seed": seed, "embedding_learning_rate": rate,
                                "endpoint": endpoint, "checkpoint_epoch": epoch}
                for field in ("train_accuracy", "train_loss", "val_accuracy", "val_loss"):
                    endpoint_row[field] = float(history[field])
                for field in ("test_accuracy", "test_loss", "test_negation_accuracy", "test_no_negation_accuracy"):
                    endpoint_row[field] = float(test[field])
                endpoint_runs.append(endpoint_row)
                row.update({f"{endpoint}_{field}": value for field, value in endpoint_row.items()
                            if field not in {"config_id", "seed", "embedding_learning_rate", "endpoint"}})
            for field in ("total_params", "non_embedding_params", "embedding_params", "trainable_params", "optimizer_steps"):
                row[field] = run["metrics"][field]
            runs.append(row)
    summaries, endpoint_summaries = [], []
    for config_id, rate in RATES.items():
        selected = [row for row in runs if row["config_id"] == config_id]
        summary = {"config_id": config_id, "embedding_learning_rate": rate, "n_runs": len(selected),
                   "selected_epochs": ";".join(str(row["selected_epoch"]) for row in selected),
                   "stop_epochs": ";".join(str(row["stop_epoch"]) for row in selected)}
        for endpoint in ("fixed15", "early_stop"):
            endpoint_row = {"config_id": config_id, "embedding_learning_rate": rate,
                            "endpoint": endpoint, "n_runs": len(selected)}
            for field in ("checkpoint_epoch", "train_accuracy", "train_loss", "val_accuracy", "val_loss",
                          "test_accuracy", "test_loss", "test_negation_accuracy", "test_no_negation_accuracy"):
                values = aggregate([row[f"{endpoint}_{field}"] for row in selected])
                endpoint_row.update({f"{field}_{stat}": value for stat, value in values.items()})
                summary.update({f"{endpoint}_{field}_{stat}": value for stat, value in values.items()})
            endpoint_summaries.append(endpoint_row)
        summary.update({f"actual_train_seconds_{stat}": value for stat, value in aggregate([row["actual_train_seconds"] for row in selected]).items()})
        summaries.append(summary)
    comparisons = [(f"early_stop_minus_fixed15_at_{config_id}", config_id, "fixed15", config_id, "early_stop") for config_id in RATES]
    comparisons += [(f"{config_id}_minus_1e-3_at_{endpoint}", "emb_lr_1e-3", endpoint, config_id, endpoint)
                    for config_id in ("emb_lr_3e-4", "emb_lr_1e-4") for endpoint in ("fixed15", "early_stop")]
    by_run = {(row["config_id"], row["seed"]): row for row in runs}
    paired, effects = [], []
    for effect, left_config, left_endpoint, right_config, right_endpoint in comparisons:
        for seed in seeds:
            a, b = by_run[(left_config, seed)], by_run[(right_config, seed)]
            paired.append({"effect": effect, "seed": seed,
                           "val_accuracy_difference_pp": 100 * (b[f"{right_endpoint}_val_accuracy"] - a[f"{left_endpoint}_val_accuracy"]),
                           "test_accuracy_difference_pp": 100 * (b[f"{right_endpoint}_test_accuracy"] - a[f"{left_endpoint}_test_accuracy"]),
                           "val_loss_difference": b[f"{right_endpoint}_val_loss"] - a[f"{left_endpoint}_val_loss"],
                           "test_loss_difference": b[f"{right_endpoint}_test_loss"] - a[f"{left_endpoint}_test_loss"]})
        selected = [row for row in paired if row["effect"] == effect]
        row = {"effect": effect, "control_config": left_config, "control_endpoint": left_endpoint,
               "treatment_config": right_config, "treatment_endpoint": right_endpoint, "n_paired_seeds": len(selected)}
        for field in ("val_accuracy_difference_pp", "test_accuracy_difference_pp", "val_loss_difference", "test_loss_difference"):
            row.update({f"{field}_{stat}": value for stat, value in aggregate([r[field] for r in selected]).items()})
        effects.append(row)
    return runs, summaries, endpoint_runs, endpoint_summaries, paired, effects


def epoch_tables(records, decisions, seeds):
    rows = []
    for config_id, rate in RATES.items():
        for seed in seeds:
            run, decision = records[(config_id, seed)], decisions[(config_id, seed)]
            for history, test in zip(run["history"], run["epochs"]):
                epoch = int(history["epoch"])
                row = {"config_id": config_id, "seed": seed, "embedding_learning_rate": rate,
                       "epoch": epoch, "n_test": int(test["n"]),
                       "restored_checkpoint": epoch == decision["selected_epoch"],
                       "replay_stop_epoch": epoch == decision["stop_epoch"]}
                row.update({field: float(history[field]) for field in ("train_accuracy", "train_loss", "val_accuracy", "val_loss")})
                row.update({field: float(test[field]) for field in ("test_accuracy", "test_loss", "test_negation_accuracy", "test_no_negation_accuracy")})
                rows.append(row)
    summaries = []
    for config_id, rate in RATES.items():
        for epoch in range(1, 16):
            selected = [row for row in rows if row["config_id"] == config_id and row["epoch"] == epoch]
            row = {"config_id": config_id, "embedding_learning_rate": rate, "epoch": epoch,
                   "n_runs": len(selected), "n_test_per_run": selected[0]["n_test"],
                   "n_restored_checkpoints": sum(r["restored_checkpoint"] for r in selected),
                   "n_replay_stops": sum(r["replay_stop_epoch"] for r in selected)}
            for field in ("train_accuracy", "train_loss", "val_accuracy", "val_loss", "test_accuracy",
                          "test_loss", "test_negation_accuracy", "test_no_negation_accuracy"):
                row.update({f"{field}_{stat}": value for stat, value in aggregate([r[field] for r in selected]).items()})
            summaries.append(row)
    return rows, summaries


def load_records(output, seeds):
    protocol = json.loads((output / "protocol.json").read_text())
    selection = json.loads((output / "selection.json").read_text())
    experiment = json.loads((output / "experiment.json").read_text())
    records, hashes = {}, {}
    for config_id in RATES:
        for seed in seeds:
            folder = output / "runs" / f"{config_id}_seed{seed}"
            names = ("config.json", "metrics.json", "history.csv", "epoch_test_metrics.csv")
            missing = [name for name in names if not (folder / name).is_file()]
            if missing:
                raise ValueError(f"{folder}: missing {missing}")
            checkpoints = [folder / f"checkpoint_epoch_{epoch:02d}.pt" for epoch in range(1, 16)]
            if any(not path.is_file() or path.stat().st_size == 0 for path in checkpoints):
                raise ValueError(f"{folder}: missing or empty per-epoch checkpoint")
            records[(config_id, seed)] = {"config": json.loads((folder / "config.json").read_text()),
                                           "metrics": json.loads((folder / "metrics.json").read_text()),
                                           "history": read_csv(folder / "history.csv"),
                                           "epochs": read_csv(folder / "epoch_test_metrics.csv")}
            hashes[f"{config_id}_seed{seed}"] = {name: sha256(folder / name) for name in names}
    verification = validate_records(records, seeds)
    common = verification["common_settings"]
    for split, expected in common["data_sha256"].items():
        if sha256(ROOT / "data" / f"{split}.csv") != expected:
            raise ValueError(f"Current data differs from recorded data: {split}")
    if sha256(Path(common["embedding_path"])) != common["embedding_sha256"]:
        raise ValueError("GloVe source changed after training")
    environment = experiment.get("environment", {})
    if not str(common["device"]).startswith("cuda") or not environment.get("device_name"):
        raise ValueError("GPU execution metadata is missing")
    verification["hardware"] = {"environment": environment, "execution": protocol.get("execution")}
    decisions, ranking = audit_selection(records, selection, seeds)
    verification["validation_only_ranking_verified"] = ranking
    return records, protocol, selection, verification, decisions, hashes


def make_figures(records, decisions, endpoint_summaries, output, seeds):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    colors = {"train": "#228833", "val": "#4477AA", "test": "#AA3377"}
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.4), layout="constrained")
    epochs = np.arange(1, 16)
    for column, (config_id, rate) in enumerate(RATES.items()):
        restored = [decisions[(config_id, seed)]["selected_epoch"] for seed in seeds]
        stopped = [decisions[(config_id, seed)]["stop_epoch"] for seed in seeds]
        for row_index, suffix, scale in ((0, "accuracy", 100), (1, "loss", 1)):
            ax = axes[row_index, column]
            for split in ("train", "val", "test"):
                values = np.array([[float(row[f"{split}_{suffix}"]) * scale for row in
                                    (records[(config_id, seed)]["epochs"] if split == "test" else records[(config_id, seed)]["history"])]
                                   for seed in seeds])
                mean, sd = values.mean(axis=0), values.std(axis=0, ddof=1)
                ax.plot(epochs, mean, color=colors[split], label=split.title(), linewidth=2,
                        linestyle=":" if split == "test" else "-")
                ax.fill_between(epochs, mean - sd, mean + sd, color=colors[split], alpha=.1)
            for seed, selected_epoch in zip(seeds, restored):
                value = float(records[(config_id, seed)]["history"][selected_epoch - 1][f"val_{suffix}"]) * scale
                ax.scatter(selected_epoch, value, facecolors="white", edgecolors=colors["val"], s=38, zorder=4)
            ax.set(xlabel="Epoch", ylabel="Accuracy (%)" if scale == 100 else "BCE", xticks=(1, 5, 10, 15))
            ax.grid(axis="y", alpha=.15)
            if row_index == 0:
                ax.set_title(f"Embedding LR {rate:g}\nRestored: {restored}; stopped: {stopped}", fontsize=10)
    axes[0, 0].legend(frameon=False)
    fig.suptitle("Complete 15-epoch diagnostic trajectories | means ± sample SD across three seeds\nOpen circles: validation-selected restored checkpoints; early stopping replay uses validation BCE only", fontsize=13)
    for extension in ("png", "pdf"):
        fig.savefig(figures / f"epoch_curves.{extension}", dpi=180)
    plt.close(fig)

    by_endpoint = {(row["config_id"], row["endpoint"]): row for row in endpoint_summaries}
    fig, axes = plt.subplots(1, 2, figsize=(11.7, 5), layout="constrained")
    x = np.arange(3)
    for ax, metric, scale, title, ylabel in (
        (axes[0], "test_accuracy", 100, "Test accuracy", "Accuracy (%)"),
        (axes[1], "test_loss", 1, "Test BCE", "BCE"),
    ):
        for endpoint, offset, label, color in (("fixed15", -.18, "Epoch 15", "#999999"),
                                               ("early_stop", .18, "Restored early-stop checkpoint", "#4477AA")):
            means = [by_endpoint[(config_id, endpoint)][f"{metric}_mean"] * scale for config_id in RATES]
            deviations = [by_endpoint[(config_id, endpoint)][f"{metric}_std"] * scale for config_id in RATES]
            ax.bar(x + offset, means, yerr=deviations, width=.32, capsize=4, color=color, label=label)
            for center, mean, sd in zip(x + offset, means, deviations):
                ax.text(center, mean + sd + (.9 if scale == 100 else .025), f"{mean:.2f}", ha="center", fontsize=9)
        ax.set(title=title, xticks=x, xticklabels=[f"{rate:g}" for rate in RATES.values()],
               xlabel="Embedding learning rate", ylabel=ylabel)
        ax.grid(axis="y", alpha=.15)
        if scale == 100:
            ax.set_ylim(0, 100)
        else:
            ax.set_ylim(bottom=0)
            low, high = ax.get_ylim()
            ax.set_ylim(low, high * 1.1)
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("Fixed endpoint versus validation-BCE stopping replay | mean ± sample SD", fontsize=14)
    for extension in ("png", "pdf"):
        fig.savefig(figures / f"endpoint_comparison.{extension}", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/early_stop_embed_lr")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    args = parser.parse_args()
    if len(args.seeds) != 3 or len(set(args.seeds)) != 3:
        parser.error("Declare exactly three distinct seeds")
    output, seeds = args.output_dir.resolve(), tuple(args.seeds)
    records, protocol, selection, verification, decisions, hashes = load_records(output, seeds)
    runs, summaries, endpoint_runs, endpoint_summaries, paired, effects = summarize(records, decisions, seeds)
    epoch_runs, epoch_summaries = epoch_tables(records, decisions, seeds)
    for name, rows in (("runs", runs), ("summary", summaries), ("endpoint_runs", endpoint_runs),
                       ("endpoint_summary", endpoint_summaries), ("paired_seed_effects", paired), ("effects", effects),
                       ("epoch_runs", epoch_runs), ("epoch_summary", epoch_summaries)):
        write_csv(output / f"{name}.csv", rows)
    report = {
        "study": "Validation-BCE stopping replay and lower embedding learning rates",
        "seeds": list(seeds), "primary_policy": "Restore the strict validation-BCE best checkpoint observed before patience-3 stopping",
        "across_lr_selection": "Higher mean selected-checkpoint validation accuracy, then lower mean selected validation BCE, then config ID",
        "rule": RULE, "selection": selection, "verification": verification,
        "summary": summaries, "endpoint_summary": endpoint_summaries, "paired_seed_effects": paired,
        "effects": effects, "protocol": protocol, "run_source_sha256": hashes,
        "optimizer_groups": {f"{config_id}_seed{seed}": run["metrics"]["optimizer_param_groups"]
                             for (config_id, seed), run in records.items()},
        "limitations": ["All 15 epochs were actually trained for diagnostic trajectories; stopping was replayed retrospectively using a predeclared validation-only rule.",
                        "Test curves were evaluated only after validation selection and are never used to choose epochs or learning rates.",
                        "Displayed restored endpoints use validation BCE, not the global best validation-accuracy checkpoint or the best test epoch.",
                        "Three seeds and a previously reused test set: descriptive exploratory comparisons; seed SD is not a confidence interval.",
                        "Replay stopping epochs do not represent actual compute savings in this diagnostic experiment."],
    }
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    make_figures(records, decisions, endpoint_summaries, output, seeds)
    print(json.dumps({"output": str(output), "selected_config_id": selection["selected_config_id"],
                      "summary": summaries, "effects": effects}, indent=2))


if __name__ == "__main__":
    main()
