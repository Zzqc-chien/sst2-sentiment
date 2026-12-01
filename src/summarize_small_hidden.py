"""Audit smaller LSTM hidden sizes against the reused h128 GloVe control."""

import argparse
import json
from pathlib import Path

import numpy as np

from summarize_early_stop import (RULE, aggregate, read_csv, replay_early_stopping,
                                  sha256, validate_optimizer_groups, write_csv)
from summarize_scaling import expected_parameters


ROOT = Path(__file__).resolve().parents[1]
WIDTHS = {"hidden32": 32, "hidden64": 64, "hidden128": 128}
RATE = .0003
FIXED = {"kind": "lstm", "embedding_dim": 300, "dropout": .5, "pooling": "last",
         "embedding_source": "glove", "trainable_embeddings": True,
         "embedding_learning_rate": RATE, "learning_rate": .001,
         "regularization": "none", "reg_lambda": 0.0, "max_epochs": 15,
         "early_stopping": False, "primary_endpoint": "final_epoch"}
SHARED = tuple(FIXED) + ("embedding_path", "embedding_sha256", "batch_size", "optimizer",
                        "optimizer_weight_decay", "clip_grad_norm", "vocab_size", "vocab_sha256",
                        "vocab_min_freq", "max_vocab", "max_length", "effective_rows", "data_sha256",
                        "device", "num_threads", "num_layers", "bidirectional", "code_sha256")
ENDPOINT_FIELDS = ("train_accuracy", "train_loss", "val_accuracy", "val_loss", "test_accuracy",
                   "test_loss", "test_negation_accuracy", "test_no_negation_accuracy")


def run_paths(output, control, seeds):
    return {(name, seed): (control / "runs" / f"emb_lr_3e-4_seed{seed}" if width == 128
                          else output / "runs" / f"{name}_seed{seed}")
            for name, width in WIDTHS.items() for seed in seeds}


def validate_records(records, seeds):
    if set(records) != {(name, seed) for name in WIDTHS for seed in seeds}:
        raise ValueError("Incomplete or unexpected hidden-size registry")
    common = None
    for (name, seed), run in records.items():
        config, metrics = run["config"], run["metrics"]
        actual_id = "emb_lr_3e-4" if name == "hidden128" else name
        if config.get("config_id") != actual_id or config.get("seed") != seed or config.get("hidden_size") != WIDTHS[name]:
            raise ValueError("Comparison name, original run identity, seed or hidden size is incorrect")
        for field, value in FIXED.items():
            if config.get(field) != value:
                raise ValueError(f"Unexpected fixed comparison setting: {field}")
        current = {field: config.get(field) for field in SHARED}
        if common is None:
            common = current
        elif common != current:
            differing = [field for field in SHARED if common[field] != current[field]]
            raise ValueError(f"Hidden-size comparison also changes {differing}")
        if not metrics.get("training_complete") or metrics.get("epochs_trained") != 15 or metrics.get("optimizer_steps") != 1635:
            raise ValueError("Each complete trajectory requires 15 epochs and 1,635 updates")
        if metrics.get("save_every_epoch") is not True or metrics.get("epoch_checkpoint_epochs") != list(range(1, 16)):
            raise ValueError("All 15 epoch checkpoints must be recorded")
        if [int(row["epoch"]) for row in run["history"]] != list(range(1, 16)) or [int(row["epoch"]) for row in run["epochs"]] != list(range(1, 16)):
            raise ValueError("History and test curves must each include all 15 ordered epochs")
        for field, key in (("val_accuracy", "final_val_accuracy"), ("val_loss", "final_val_loss")):
            if not np.isclose(float(run["history"][-1][field]), metrics[key], atol=1e-12, rtol=0):
                raise ValueError("Final validation history differs from the saved metrics")
        if {int(row["n"]) for row in run["epochs"]} != {1821}:
            raise ValueError("All epoch test curves must use the same full 1,821-example test set")
        for row in run["epochs"]:
            for field in ENDPOINT_FIELDS[4:]:
                if not np.isfinite(float(row[field])):
                    raise ValueError("Non-finite test metric")
            accuracy = float(row["test_accuracy"])
            if not 0 <= accuracy <= 1 or not np.isclose(accuracy * int(row["n"]), round(accuracy * int(row["n"])), atol=1e-8, rtol=0):
                raise ValueError("Epoch test accuracy does not correspond to an integer correct count")
        if metrics.get("test_evaluated"):
            for field in ("test_accuracy", "test_loss"):
                if not np.isclose(float(run["epochs"][-1][field]), metrics[field], atol=1e-10, rtol=0):
                    raise ValueError("Final epoch curve differs from the legacy final-checkpoint evaluation")
        for field, expected in expected_parameters(config["vocab_size"], 300, WIDTHS[name]).items():
            if metrics.get(field) != expected:
                raise ValueError(f"Incorrect model parameter count: {field}")
        if metrics.get("trainable_params") != metrics["total_params"] or metrics.get("embedding_trainable_params") != metrics["embedding_params"]:
            raise ValueError("All model and embedding parameters must remain trainable")
        metadata = metrics.get("embedding_metadata", {})
        if metadata.get("trainable") is not True or metadata.get("source_sha256") != config["embedding_sha256"]:
            raise ValueError("GloVe source or embedding trainability differs from the declaration")
        validate_optimizer_groups(metrics, RATE)
    for seed in seeds:
        hashes = [records[(name, seed)]["metrics"].get("initial_embedding_sha256") for name in WIDTHS]
        if not hashes[0] or len(set(hashes)) != 1:
            raise ValueError(f"Hidden sizes do not share initial embedding weights for seed {seed}")
    return {"common_settings": common, "runs_verified": len(records), "epoch_checkpoints_verified": len(records) * 15,
            "new_training_runs": 6, "reused_control_runs": 3,
            "matching_initial_embeddings_per_seed": True,
            "encoder_classifier_initialization": "Different hidden sizes naturally have different parameter shapes and initial tensors"}


def audit_selection(records, selection, seeds):
    if selection.get("rule") != RULE or selection.get("test_used") is not False or selection.get("seeds") != list(seeds):
        raise ValueError("Selection must use the declared validation-only BCE stopping rule")
    decisions = {(row["config_id"], row["seed"]): row for row in selection.get("per_run", [])}
    if set(decisions) != set(records) or len(selection["per_run"]) != len(records):
        raise ValueError("Stopping decisions are incomplete or duplicated")
    for key, run in records.items():
        actual, expected = decisions[key], replay_early_stopping(run["history"])
        if actual.get("hidden_size") != WIDTHS[key[0]] or actual.get("embedding_learning_rate") != RATE:
            raise ValueError("Stopping decision has the wrong hidden size or embedding learning rate")
        if Path(actual.get("run_path", "")).resolve() != run["path"].resolve():
            raise ValueError("Stopping decision refers to the wrong actual run path")
        for field in ("selected_epoch", "stop_epoch", "stopped_early"):
            if actual.get(field) != expected[field]:
                raise ValueError(f"Stopping decision differs from validation replay: {field}")
        for field in ("best_val_accuracy", "best_val_loss"):
            if not np.isclose(actual.get(field, np.nan), expected[field], atol=1e-12, rtol=0):
                raise ValueError("Selected validation metrics differ from BCE-prefix replay")
    ranking = []
    for name, width in WIDTHS.items():
        selected = [decisions[(name, seed)] for seed in seeds]
        metrics = records[(name, seeds[0])]["metrics"]
        ranking.append({"config_id": name, "hidden_size": width, "n_runs": len(seeds),
                        "selected_val_accuracy_mean": aggregate([row["best_val_accuracy"] for row in selected])["mean"],
                        "selected_val_loss_mean": aggregate([row["best_val_loss"] for row in selected])["mean"],
                        "non_embedding_params": metrics["non_embedding_params"], "total_params": metrics["total_params"]})
    ranking.sort(key=lambda row: (-round(row["selected_val_accuracy_mean"], 12), row["selected_val_loss_mean"],
                                  row["non_embedding_params"], row["config_id"]))
    if len(selection.get("ranking", [])) != len(ranking):
        raise ValueError("Validation width ranking is incomplete")
    for actual, expected in zip(selection["ranking"], ranking):
        for field in ("config_id", "hidden_size", "n_runs", "non_embedding_params", "total_params"):
            if actual.get(field) != expected[field]:
                raise ValueError(f"Validation width ranking differs in {field}")
        for field in ("selected_val_accuracy_mean", "selected_val_loss_mean"):
            if not np.isclose(actual.get(field, np.nan), expected[field], atol=1e-12, rtol=0):
                raise ValueError("Validation width ranking has incorrect means")
    if selection.get("selected_config_id") != ranking[0]["config_id"]:
        raise ValueError("Selected width is inconsistent with the validation-only ranking")
    return decisions, ranking


def summarize(records, decisions, seeds):
    runs, endpoint_runs, epoch_runs = [], [], []
    for name, width in WIDTHS.items():
        for seed in seeds:
            run, decision = records[(name, seed)], decisions[(name, seed)]
            metrics = run["metrics"]
            baseline = records[("hidden128", seed)]["metrics"]
            row = {"config_id": name, "original_config_id": run["config"]["config_id"], "hidden_size": width,
                   "seed": seed, "reused_control": width == 128, "run_path": str(run["path"]),
                   **{field: decision[field] for field in ("selected_epoch", "stop_epoch", "stopped_early")},
                   "actual_train_seconds": metrics["train_seconds"], "executed_training_epochs": 15}
            for field in ("total_params", "embedding_params", "non_embedding_params", "trainable_params"):
                row[field] = metrics[field]
            row.update({"total_parameter_reduction": baseline["total_params"] - metrics["total_params"],
                        "total_parameter_reduction_fraction": 1 - metrics["total_params"] / baseline["total_params"],
                        "non_embedding_reduction_fraction": 1 - metrics["non_embedding_params"] / baseline["non_embedding_params"],
                        "embedding_fraction_of_total": metrics["embedding_params"] / metrics["total_params"]})
            for endpoint, epoch in (("fixed15", 15), ("early_stop", decision["selected_epoch"])):
                history, test = run["history"][epoch - 1], run["epochs"][epoch - 1]
                entry = {"config_id": name, "hidden_size": width, "seed": seed, "endpoint": endpoint,
                         "checkpoint_epoch": epoch}
                entry.update({field: float(history[field]) for field in ENDPOINT_FIELDS[:4]})
                entry.update({field: float(test[field]) for field in ENDPOINT_FIELDS[4:]})
                endpoint_runs.append(entry)
                row.update({f"{endpoint}_{field}": value for field, value in entry.items() if field not in
                            {"config_id", "hidden_size", "seed", "endpoint"}})
            runs.append(row)
            for history, test in zip(run["history"], run["epochs"]):
                epoch = int(history["epoch"])
                entry = {"config_id": name, "hidden_size": width, "seed": seed, "epoch": epoch,
                         "n_test": int(test["n"]), "restored_checkpoint": epoch == decision["selected_epoch"],
                         "replay_stop_epoch": epoch == decision["stop_epoch"]}
                entry.update({field: float(history[field]) for field in ENDPOINT_FIELDS[:4]})
                entry.update({field: float(test[field]) for field in ENDPOINT_FIELDS[4:]})
                epoch_runs.append(entry)
    summaries, endpoint_summaries, epoch_summaries = [], [], []
    for name, width in WIDTHS.items():
        selected = [row for row in runs if row["config_id"] == name]
        summary = {"config_id": name, "hidden_size": width, "n_runs": len(selected), "reused_control": width == 128,
                   "selected_epochs": ";".join(str(row["selected_epoch"]) for row in selected),
                   "stop_epochs": ";".join(str(row["stop_epoch"]) for row in selected)}
        for field in ("total_params", "embedding_params", "non_embedding_params", "trainable_params",
                      "total_parameter_reduction", "total_parameter_reduction_fraction", "non_embedding_reduction_fraction",
                      "embedding_fraction_of_total"):
            values = {row[field] for row in selected}
            if len(values) != 1:
                raise ValueError("Within-width parameter counts are inconsistent")
            summary[field] = selected[0][field]
        for endpoint in ("fixed15", "early_stop"):
            entry = {"config_id": name, "hidden_size": width, "endpoint": endpoint, "n_runs": len(seeds)}
            for field in ("checkpoint_epoch",) + ENDPOINT_FIELDS:
                for stat, value in aggregate([row[f"{endpoint}_{field}"] for row in selected]).items():
                    entry[f"{field}_{stat}"] = value
                    summary[f"{endpoint}_{field}_{stat}"] = value
            endpoint_summaries.append(entry)
        summary.update({f"actual_train_seconds_{stat}": value for stat, value in aggregate([row["actual_train_seconds"] for row in selected]).items()})
        summaries.append(summary)
        for epoch in range(1, 16):
            rows = [row for row in epoch_runs if row["config_id"] == name and row["epoch"] == epoch]
            entry = {"config_id": name, "hidden_size": width, "epoch": epoch, "n_runs": len(rows),
                     "n_test_per_run": 1821, "n_restored_checkpoints": sum(row["restored_checkpoint"] for row in rows),
                     "n_replay_stops": sum(row["replay_stop_epoch"] for row in rows)}
            for field in ENDPOINT_FIELDS:
                entry.update({f"{field}_{stat}": value for stat, value in aggregate([row[field] for row in rows]).items()})
            epoch_summaries.append(entry)
    comparisons = [(f"{name}_minus_hidden128_at_{endpoint}", "hidden128", endpoint, name, endpoint)
                   for name in ("hidden32", "hidden64") for endpoint in ("fixed15", "early_stop")]
    comparisons += [(f"early_stop_minus_fixed15_at_{name}", name, "fixed15", name, "early_stop") for name in WIDTHS]
    by_run = {(row["config_id"], row["seed"]): row for row in runs}
    paired, effects = [], []
    for effect, left_name, left_endpoint, right_name, right_endpoint in comparisons:
        for seed in seeds:
            a, b = by_run[(left_name, seed)], by_run[(right_name, seed)]
            paired.append({"effect": effect, "seed": seed,
                           "val_accuracy_difference_pp": 100 * (b[f"{right_endpoint}_val_accuracy"] - a[f"{left_endpoint}_val_accuracy"]),
                           "test_accuracy_difference_pp": 100 * (b[f"{right_endpoint}_test_accuracy"] - a[f"{left_endpoint}_test_accuracy"]),
                           "val_loss_difference": b[f"{right_endpoint}_val_loss"] - a[f"{left_endpoint}_val_loss"],
                           "test_loss_difference": b[f"{right_endpoint}_test_loss"] - a[f"{left_endpoint}_test_loss"]})
        selected = [row for row in paired if row["effect"] == effect]
        entry = {"effect": effect, "control_config": left_name, "control_endpoint": left_endpoint,
                 "treatment_config": right_name, "treatment_endpoint": right_endpoint, "n_paired_seeds": len(selected)}
        for field in ("val_accuracy_difference_pp", "test_accuracy_difference_pp", "val_loss_difference", "test_loss_difference"):
            entry.update({f"{field}_{stat}": value for stat, value in aggregate([row[field] for row in selected]).items()})
        effects.append(entry)
    return {"runs": runs, "summary": summaries, "endpoint_runs": endpoint_runs, "endpoint_summary": endpoint_summaries,
            "epoch_runs": epoch_runs, "epoch_summary": epoch_summaries, "paired_seed_effects": paired, "effects": effects}


def load_records(output, control, seeds):
    records, hashes = {}, {}
    for key, folder in run_paths(output, control, seeds).items():
        names = ("config.json", "metrics.json", "history.csv", "epoch_test_metrics.csv")
        missing = [name for name in names if not (folder / name).is_file()]
        if missing:
            raise ValueError(f"{folder}: missing {missing}")
        if any(not (folder / f"checkpoint_epoch_{epoch:02d}.pt").is_file() for epoch in range(1, 16)):
            raise ValueError(f"{folder}: incomplete saved checkpoint trajectory")
        records[key] = {"path": folder.resolve(), "config": json.loads((folder / "config.json").read_text()),
                        "metrics": json.loads((folder / "metrics.json").read_text()),
                        "history": read_csv(folder / "history.csv"), "epochs": read_csv(folder / "epoch_test_metrics.csv")}
        hashes[f"{key[0]}_seed{key[1]}"] = {name: sha256(folder / name) for name in names}
    protocol = json.loads((output / "protocol.json").read_text())
    selection = json.loads((output / "selection.json").read_text())
    verification = validate_records(records, seeds)
    common = verification["common_settings"]
    if sha256(Path(common["embedding_path"])) != common["embedding_sha256"]:
        raise ValueError("GloVe vector source changed after training")
    for split, expected in common["data_sha256"].items():
        if sha256(ROOT / "data" / f"{split}.csv") != expected:
            raise ValueError(f"Current data differs from the recorded source: {split}")
    environment = json.loads((output / "experiment.json").read_text()).get("environment", {})
    control_environment = json.loads((control / "experiment.json").read_text()).get("environment", {})
    if not str(common["device"]).startswith("cuda") or not environment.get("device_name"):
        raise ValueError("GPU metadata is missing")
    for field in ("device", "device_name", "torch_cuda_version"):
        if environment.get(field) != control_environment.get(field):
            raise ValueError(f"New runs and reused controls differ in GPU metadata: {field}")
    verification["hardware"] = {"new_environment": environment, "control_environment": control_environment,
                                "execution": protocol.get("execution")}
    decisions, ranking = audit_selection(records, selection, seeds)
    verification["validation_only_ranking_verified"] = ranking
    assets_path = output / "source_assets.json"
    if not assets_path.is_file():
        assets_path = control / "source_assets.json"
    source_assets = json.loads(assets_path.read_text()) if assets_path.is_file() else None
    return records, protocol, selection, verification, decisions, hashes, source_assets


def make_figures(records, decisions, tables, output, seeds):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    rows = tables["summary"]
    x = np.arange(3)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    embedding = np.array([row["embedding_params"] for row in rows]) / 1e6
    non_embedding = np.array([row["non_embedding_params"] for row in rows]) / 1e6
    axes[0].bar(x, embedding, color="#BBBBBB", label="Embedding", width=.6)
    axes[0].bar(x, non_embedding, bottom=embedding, color="#4477AA", label="Encoder + classifier", width=.6)
    for i, row in enumerate(rows):
        axes[0].text(i, row["total_params"] / 1e6 + .025,
                     f"{row['total_params']/1e6:.3f}M\n{row['total_parameter_reduction_fraction']:.2%} fewer than h128",
                     ha="center", va="bottom", fontsize=9)
    axes[0].set(xticks=x, xticklabels=WIDTHS.values(), xlabel="Hidden size", ylabel="Trainable parameters (millions)",
                ylim=(0, 3.3), title="Parameter count")
    axes[0].legend(frameon=False)
    for endpoint, offset, label, color in (("fixed15", -.18, "Epoch 15", "#999999"),
                                           ("early_stop", .18, "BCE early-stop restored", "#4477AA")):
        means = [row[f"{endpoint}_test_accuracy_mean"] * 100 for row in rows]
        errors = [row[f"{endpoint}_test_accuracy_std"] * 100 for row in rows]
        axes[1].bar(x + offset, means, yerr=errors, width=.32, capsize=4, color=color, label=label)
        for center, mean, error in zip(x + offset, means, errors):
            axes[1].text(center, mean + error + 1, f"{mean:.2f}", ha="center", fontsize=9)
    axes[1].set(xticks=x, xticklabels=WIDTHS.values(), xlabel="Hidden size", ylabel="Test accuracy (%)",
                ylim=(0, 100), title="Test accuracy · mean ± sample SD")
    axes[1].legend(frameon=False, fontsize=9)
    axes[1].grid(axis="y", alpha=.15)
    fig.suptitle("Smaller hidden states | GloVe 6B 300d, embedding LR 3e-4", fontsize=14)
    for extension in ("png", "pdf"):
        fig.savefig(figures / f"parameters_and_accuracy.{extension}", dpi=180)
    plt.close(fig)

    colors = {"train": "#228833", "val": "#4477AA", "test": "#AA3377"}
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.3), sharey="row", layout="constrained")
    epochs = np.arange(1, 16)
    for column, (name, width) in enumerate(WIDTHS.items()):
        selected = [decisions[(name, seed)]["selected_epoch"] for seed in seeds]
        stopped = [decisions[(name, seed)]["stop_epoch"] for seed in seeds]
        for row_index, suffix, scale in ((0, "accuracy", 100), (1, "loss", 1)):
            ax = axes[row_index, column]
            for split in ("train", "val", "test"):
                values = np.array([[float(row[f"{split}_{suffix}"]) * scale for row in
                                    (records[(name, seed)]["epochs"] if split == "test" else records[(name, seed)]["history"])]
                                   for seed in seeds])
                mean, sd = values.mean(axis=0), values.std(axis=0, ddof=1)
                ax.plot(epochs, mean, color=colors[split], label=split.title(), linewidth=2,
                        linestyle=":" if split == "test" else "-")
                ax.fill_between(epochs, mean - sd, mean + sd, color=colors[split], alpha=.1)
            for seed, epoch in zip(seeds, selected):
                ax.scatter(epoch, float(records[(name, seed)]["history"][epoch - 1][f"val_{suffix}"]) * scale,
                           facecolors="white", edgecolors=colors["val"], s=38, zorder=4)
            ax.set(xlabel="Epoch", xticks=(1, 5, 10, 15))
            if column == 0:
                ax.set_ylabel("Accuracy (%)" if scale == 100 else "BCE")
            ax.grid(axis="y", alpha=.15)
            if row_index == 0:
                ax.set_title(f"Hidden {width}{' (reused control)' if width == 128 else ''}\nRestored {selected}; stopped {stopped}", fontsize=10)
    axes[0, 0].legend(frameon=False)
    fig.suptitle("Complete diagnostic trajectories | means ± sample SD across three seeds\nOpen circles: BCE-selected restored validation checkpoints; training executed all 15 epochs", fontsize=13)
    for extension in ("png", "pdf"):
        fig.savefig(figures / f"epoch_curves.{extension}", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/small_hidden")
    parser.add_argument("--control-dir", type=Path, default=ROOT / "results/early_stop_embed_lr")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    args = parser.parse_args()
    if len(args.seeds) != 3 or len(set(args.seeds)) != 3:
        parser.error("Declare exactly three distinct seeds")
    output, control, seeds = args.output_dir.resolve(), args.control_dir.resolve(), tuple(args.seeds)
    records, protocol, selection, verification, decisions, hashes, assets = load_records(output, control, seeds)
    tables = summarize(records, decisions, seeds)
    for name, rows in tables.items():
        write_csv(output / f"{name}.csv", rows)
    report = {"study": "Smaller LSTM hidden sizes with unchanged GloVe embeddings",
              "seeds": list(seeds), "primary_policy": "Validation-BCE patience-3 stopping replay with restored checkpoint",
              "comparison_endpoint": "Epoch 15", "selection": selection, "verification": verification,
              "summary": tables["summary"], "effects": tables["effects"],
              "source_assets": assets, "protocol": protocol, "run_source_sha256": hashes,
              "limitations": ["Six new training runs; three existing h128 controls reused without retraining.",
                              "All trajectories contain 15 executed epochs; early stopping is a predeclared validation-only replay and claims no realized compute saving.",
                              "The 2,142,600 embedding parameters are unchanged; shrinking the encoder reduces total parameters much less than encoder parameters.",
                              "Three seeds on a repeatedly reused test set; descriptive exploratory comparisons, not independent confirmation.",
                              "Smaller widths change encoder/classifier tensor shapes; only the initial embeddings are identical within a seed.",
                              "Recorded training times come from separate executions and are not controlled inference or throughput benchmarks."]}
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    make_figures(records, decisions, tables, output, seeds)
    print(json.dumps({"output": str(output), "selected_config_id": selection["selected_config_id"],
                      "summary": tables["summary"], "effects": tables["effects"]}, indent=2))


if __name__ == "__main__":
    main()
