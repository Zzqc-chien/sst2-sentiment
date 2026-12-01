"""Audit the freshly trained hidden-128 2x2 LSTM/classifier depth study."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from summarize_early_stop import (RULE, aggregate, read_csv, replay_early_stopping,
                                  sha256, validate_optimizer_groups, write_csv)


ROOT = Path(__file__).resolve().parents[1]
FACTORS = {"lstm1_fc1": (1, 1), "lstm2_fc1": (2, 1), "lstm1_fc2": (1, 2), "lstm2_fc2": (2, 2)}
FIXED = {"kind": "lstm", "hidden_size": 128, "embedding_dim": 300, "dropout": .5,
         "pooling": "last", "embedding_source": "glove", "trainable_embeddings": True,
         "embedding_learning_rate": .0003, "learning_rate": .001, "regularization": "none",
         "reg_lambda": 0.0, "max_epochs": 15, "early_stopping": False, "primary_endpoint": "final_epoch"}
SHARED = tuple(FIXED) + ("embedding_path", "embedding_sha256", "batch_size", "optimizer",
                        "optimizer_weight_decay", "clip_grad_norm", "vocab_size", "vocab_sha256",
                        "vocab_min_freq", "max_vocab", "max_length", "effective_rows", "data_sha256",
                        "device", "num_threads", "bidirectional", "code_sha256")
FIELDS = ("train_accuracy", "train_loss", "val_accuracy", "val_loss", "test_accuracy",
          "test_loss", "test_negation_accuracy", "test_no_negation_accuracy")
PAIRS = (("second_lstm_at_fc1", "lstm1_fc1", "lstm2_fc1"),
         ("second_lstm_at_fc2", "lstm1_fc2", "lstm2_fc2"),
         ("second_fc_at_lstm1", "lstm1_fc1", "lstm1_fc2"),
         ("second_fc_at_lstm2", "lstm2_fc1", "lstm2_fc2"),
         ("combined_vs_baseline", "lstm1_fc1", "lstm2_fc2"))


def parameter_counts(vocab_size, dimension, hidden, num_layers, fc_layers):
    embedding = vocab_size * dimension
    recurrent = 4 * hidden * (dimension + hidden) + 8 * hidden
    recurrent += (num_layers - 1) * (8 * hidden ** 2 + 8 * hidden)
    classifier = hidden + 1 if fc_layers == 1 else hidden ** 2 + 2 * hidden + 1
    return {"embedding_params": embedding, "recurrent_params": recurrent, "classifier_params": classifier,
            "non_embedding_params": recurrent + classifier, "total_params": embedding + recurrent + classifier}


def validate_checkpoint(checkpoint, config, metrics, history):
    if checkpoint.get("epoch") != int(history["epoch"]) or checkpoint.get("config") != config:
        raise ValueError("Epoch checkpoint identity/configuration mismatch")
    model = checkpoint.get("model_config", {})
    for field in ("kind", "hidden_size", "embedding_dim", "dropout", "pooling", "trainable_embeddings", "num_layers", "fc_layers"):
        if model.get(field) != config[field]:
            raise ValueError(f"Epoch checkpoint model metadata differs in {field}")
    if model.get("vocab_size") != config["vocab_size"] or checkpoint.get("max_length") != config["max_length"]:
        raise ValueError("Epoch checkpoint vocabulary size or sequence limit differs")
    vocabulary = checkpoint.get("vocab")
    if not isinstance(vocabulary, dict) or len(vocabulary) != config["vocab_size"]:
        raise ValueError("Epoch checkpoint vocabulary is inconsistent")
    if hashlib.sha256(json.dumps(vocabulary, sort_keys=True).encode()).hexdigest() != config["vocab_sha256"]:
        raise ValueError("Epoch checkpoint vocabulary hash mismatch")
    for field in ("val_loss", "val_accuracy"):
        if not np.isclose(checkpoint.get(field, np.nan), float(history[field]), atol=1e-12, rtol=1e-9):
            raise ValueError("Checkpoint validation metadata differs from history")
    state = checkpoint.get("state_dict", {})
    for prefix, field in (("embedding.", "embedding_params"), ("encoder.", "recurrent_params"), ("classifier.", "classifier_params")):
        if sum(tensor.numel() for name, tensor in state.items() if name.startswith(prefix)) != metrics[field]:
            raise ValueError(f"Checkpoint tensor parameter count differs for {prefix}")
    if sum(tensor.numel() for tensor in state.values()) != metrics["total_params"]:
        raise ValueError("Checkpoint total parameter count differs")


def validate_records(records, seeds):
    if set(records) != {(name, seed) for name in FACTORS for seed in seeds}:
        raise ValueError("Incomplete depth registry")
    common = None
    for (name, seed), run in records.items():
        config, metrics = run["config"], run["metrics"]
        layers, fc = FACTORS[name]
        if config.get("config_id") != name or config.get("seed") != seed or config.get("num_layers") != layers or config.get("fc_layers") != fc:
            raise ValueError("Architecture/run identity mismatch")
        if any(config.get(field) != value for field, value in FIXED.items()):
            raise ValueError("Unexpected fixed setting")
        current = {field: config.get(field) for field in SHARED}
        if common is None:
            common = current
        elif common != current:
            raise ValueError("Depth comparison changes undeclared settings")
        if not metrics.get("training_complete") or metrics.get("epochs_trained") != 15 or metrics.get("optimizer_steps") != 1635:
            raise ValueError("Each trajectory requires 15 epochs and 1635 updates")
        if metrics.get("save_every_epoch") is not True or metrics.get("epoch_checkpoint_epochs") != list(range(1, 16)):
            raise ValueError("All 15 epoch checkpoints must be saved")
        if [int(row["epoch"]) for row in run["history"]] != list(range(1, 16)) or [int(row["epoch"]) for row in run["epochs"]] != list(range(1, 16)):
            raise ValueError("History/test curves require all 15 ordered epochs")
        for field, key in (("val_accuracy", "final_val_accuracy"), ("val_loss", "final_val_loss")):
            if not np.isclose(float(run["history"][-1][field]), metrics[key], atol=1e-12, rtol=0):
                raise ValueError("Final validation history differs from metrics")
        for row in run["epochs"]:
            if int(row["n"]) != 1821 or any(not np.isfinite(float(row[field])) for field in FIELDS[4:]):
                raise ValueError("Invalid epoch test sample count or metric")
            accuracy = float(row["test_accuracy"])
            if not 0 <= accuracy <= 1 or not np.isclose(accuracy * 1821, round(accuracy * 1821), atol=1e-8, rtol=0):
                raise ValueError("Epoch test accuracy does not reconcile to its sample count")
        if metrics.get("test_evaluated"):
            for field in ("test_accuracy", "test_loss"):
                if not np.isclose(float(run["epochs"][-1][field]), metrics[field], atol=1e-10, rtol=0):
                    raise ValueError("Legacy final evaluation differs from the epoch curve")
        for field, expected in parameter_counts(config["vocab_size"], 300, 128, layers, fc).items():
            if metrics.get(field) != expected:
                raise ValueError(f"Incorrect model parameter count: {field}")
        if metrics.get("trainable_params") != metrics["total_params"] or metrics.get("embedding_trainable_params") != metrics["embedding_params"]:
            raise ValueError("All model parameters must remain trainable")
        metadata = metrics.get("embedding_metadata", {})
        if metadata.get("trainable") is not True or metadata.get("source_sha256") != config["embedding_sha256"]:
            raise ValueError("Embedding source/trainability mismatch")
        validate_optimizer_groups(metrics, .0003)
    for seed in seeds:
        hashes = [records[(name, seed)]["metrics"].get("initial_embedding_sha256") for name in FACTORS]
        if not hashes[0] or len(set(hashes)) != 1:
            raise ValueError(f"Initial embeddings differ across architectures for seed {seed}")
    return {"common_settings": common, "runs_verified": len(records), "new_training_runs": len(records),
            "matching_initial_embeddings_per_seed": True, "actual_epoch_checkpoint_metadata_verified": len(records) * 15}


def audit_selection(records, selection, seeds):
    if selection.get("rule") != RULE or selection.get("test_used") is not False or selection.get("seeds") != list(seeds):
        raise ValueError("Selection must use the declared validation-only BCE replay")
    decisions = {(row["config_id"], row["seed"]): row for row in selection.get("per_run", [])}
    if set(decisions) != set(records) or len(selection["per_run"]) != len(records):
        raise ValueError("Stopping decisions are incomplete or duplicated")
    for key, run in records.items():
        actual, expected = decisions[key], replay_early_stopping(run["history"])
        if actual.get("num_layers") != FACTORS[key[0]][0] or actual.get("fc_layers") != FACTORS[key[0]][1] or actual.get("embedding_learning_rate") != .0003:
            raise ValueError("Stopping decision has the wrong architecture/rate")
        if Path(actual.get("run_path", "")).resolve() != run["path"].resolve():
            raise ValueError("Stopping decision refers to the wrong run path")
        for field in ("selected_epoch", "stop_epoch", "stopped_early"):
            if actual.get(field) != expected[field]:
                raise ValueError("Stopping decision differs from validation-prefix replay")
        for field in ("best_val_accuracy", "best_val_loss"):
            if not np.isclose(actual.get(field, np.nan), expected[field], atol=1e-12, rtol=0):
                raise ValueError("Selected validation metric differs from replay")
    ranking = []
    for name, (layers, fc) in FACTORS.items():
        selected = [decisions[(name, seed)] for seed in seeds]
        metrics = records[(name, seeds[0])]["metrics"]
        ranking.append({"config_id": name, "num_layers": layers, "fc_layers": fc, "n_runs": len(seeds),
                        "selected_val_accuracy_mean": aggregate([r["best_val_accuracy"] for r in selected])["mean"],
                        "selected_val_loss_mean": aggregate([r["best_val_loss"] for r in selected])["mean"],
                        "non_embedding_params": metrics["non_embedding_params"], "total_params": metrics["total_params"]})
    ranking.sort(key=lambda row: (-round(row["selected_val_accuracy_mean"], 12), row["selected_val_loss_mean"], row["non_embedding_params"], row["config_id"]))
    if len(selection.get("ranking", [])) != len(ranking):
        raise ValueError("Incomplete validation ranking")
    for actual, expected in zip(selection["ranking"], ranking):
        for field in ("config_id", "num_layers", "fc_layers", "n_runs", "non_embedding_params", "total_params"):
            if actual.get(field) != expected[field]:
                raise ValueError("Validation architecture ranking differs")
        for field in ("selected_val_accuracy_mean", "selected_val_loss_mean"):
            if not np.isclose(actual.get(field, np.nan), expected[field], atol=1e-12, rtol=0):
                raise ValueError("Validation ranking means differ")
    if selection.get("selected_config_id") != ranking[0]["config_id"]:
        raise ValueError("Selected architecture differs from validation-only ranking")
    return decisions, ranking


def summarize(records, decisions, seeds):
    runs, endpoints, epochs = [], [], []
    for name, (layers, fc) in FACTORS.items():
        for seed in seeds:
            run, decision = records[(name, seed)], decisions[(name, seed)]
            metrics = run["metrics"]
            row = {"config_id": name, "num_layers": layers, "fc_layers": fc, "seed": seed,
                   **{field: decision[field] for field in ("selected_epoch", "stop_epoch", "stopped_early")},
                   "actual_train_seconds": metrics["train_seconds"], "executed_training_epochs": 15}
            for field in ("total_params", "embedding_params", "recurrent_params", "classifier_params", "non_embedding_params", "trainable_params"):
                row[field] = metrics[field]
            for endpoint, epoch in (("fixed15", 15), ("early_stop", decision["selected_epoch"])):
                history, test = run["history"][epoch - 1], run["epochs"][epoch - 1]
                values = {**{field: float(history[field]) for field in FIELDS[:4]}, **{field: float(test[field]) for field in FIELDS[4:]}}
                endpoints.append({"config_id": name, "seed": seed, "endpoint": endpoint, "checkpoint_epoch": epoch, **values})
                row.update({f"{endpoint}_{field}": value for field, value in {"checkpoint_epoch": epoch, **values}.items()})
            runs.append(row)
            for history, test in zip(run["history"], run["epochs"]):
                epoch = int(history["epoch"])
                epochs.append({"config_id": name, "num_layers": layers, "fc_layers": fc, "seed": seed, "epoch": epoch,
                               "n_test": int(test["n"]), "restored_checkpoint": epoch == decision["selected_epoch"],
                               "replay_stop_epoch": epoch == decision["stop_epoch"],
                               **{field: float(history[field]) for field in FIELDS[:4]}, **{field: float(test[field]) for field in FIELDS[4:]}})
    summaries, endpoint_summaries, epoch_summaries = [], [], []
    for name, (layers, fc) in FACTORS.items():
        selected = [row for row in runs if row["config_id"] == name]
        summary = {"config_id": name, "num_layers": layers, "fc_layers": fc, "n_runs": len(seeds),
                   "selected_epochs": ";".join(str(row["selected_epoch"]) for row in selected),
                   "stop_epochs": ";".join(str(row["stop_epoch"]) for row in selected)}
        for field in ("total_params", "embedding_params", "recurrent_params", "classifier_params", "non_embedding_params", "trainable_params"):
            if len({row[field] for row in selected}) != 1:
                raise ValueError("Within-configuration parameter counts differ")
            summary[field] = selected[0][field]
        for endpoint in ("fixed15", "early_stop"):
            entry = {"config_id": name, "num_layers": layers, "fc_layers": fc, "endpoint": endpoint, "n_runs": len(seeds)}
            for field in ("checkpoint_epoch",) + FIELDS:
                for stat, value in aggregate([row[f"{endpoint}_{field}"] for row in selected]).items():
                    entry[f"{field}_{stat}"] = value
                    summary[f"{endpoint}_{field}_{stat}"] = value
            endpoint_summaries.append(entry)
        summary.update({f"actual_train_seconds_{stat}": value for stat, value in aggregate([row["actual_train_seconds"] for row in selected]).items()})
        summaries.append(summary)
        for epoch in range(1, 16):
            selected_epochs = [row for row in epochs if row["config_id"] == name and row["epoch"] == epoch]
            entry = {"config_id": name, "num_layers": layers, "fc_layers": fc, "epoch": epoch, "n_runs": len(seeds),
                     "n_test_per_run": 1821, "n_restored_checkpoints": sum(row["restored_checkpoint"] for row in selected_epochs)}
            for field in FIELDS:
                entry.update({f"{field}_{stat}": value for stat, value in aggregate([row[field] for row in selected_epochs]).items()})
            epoch_summaries.append(entry)
    by_run = {(row["config_id"], row["seed"]): row for row in runs}
    paired, effects = [], []
    for endpoint in ("fixed15", "early_stop"):
        contrasts = [(name, {a: -1, b: 1}) for name, a, b in PAIRS]
        contrasts.append(("interaction_difference_of_differences", {"lstm1_fc1": 1, "lstm2_fc1": -1, "lstm1_fc2": -1, "lstm2_fc2": 1}))
        for effect, coefficients in contrasts:
            for seed in seeds:
                entry = {"effect": effect, "endpoint": endpoint, "seed": seed}
                for field, out, scale in (("val_accuracy", "val_accuracy_difference_pp", 100), ("test_accuracy", "test_accuracy_difference_pp", 100),
                                           ("val_loss", "val_loss_difference", 1), ("test_loss", "test_loss_difference", 1)):
                    entry[out] = scale * sum(coefficient * by_run[(name, seed)][f"{endpoint}_{field}"] for name, coefficient in coefficients.items())
                paired.append(entry)
            selected = [row for row in paired if row["effect"] == effect and row["endpoint"] == endpoint]
            entry = {"effect": effect, "endpoint": endpoint, "n_paired_seeds": len(seeds)}
            for field in ("val_accuracy_difference_pp", "test_accuracy_difference_pp", "val_loss_difference", "test_loss_difference"):
                entry.update({f"{field}_{stat}": value for stat, value in aggregate([row[field] for row in selected]).items()})
            effects.append(entry)
    return {"runs": runs, "summary": summaries, "endpoint_runs": endpoints, "endpoint_summary": endpoint_summaries,
            "epoch_runs": epochs, "epoch_summary": epoch_summaries, "paired_seed_effects": paired, "effects": effects}


def load_records(output, seeds):
    import torch

    records, hashes = {}, {}
    for name in FACTORS:
        for seed in seeds:
            folder = output / "runs" / f"{name}_seed{seed}"
            names = ("config.json", "metrics.json", "history.csv", "epoch_test_metrics.csv")
            if any(not (folder / filename).is_file() for filename in names):
                raise ValueError(f"Incomplete evaluated run: {folder}")
            config, metrics = json.loads((folder / "config.json").read_text()), json.loads((folder / "metrics.json").read_text())
            history = read_csv(folder / "history.csv")
            for epoch, row in enumerate(history, 1):
                checkpoint = torch.load(folder / f"checkpoint_epoch_{epoch:02d}.pt", map_location="cpu", weights_only=False)
                validate_checkpoint(checkpoint, config, metrics, row)
                del checkpoint
            records[(name, seed)] = {"path": folder.resolve(), "config": config, "metrics": metrics,
                                     "history": history, "epochs": read_csv(folder / "epoch_test_metrics.csv")}
            hashes[f"{name}_seed{seed}"] = {filename: sha256(folder / filename) for filename in names}
    verification = validate_records(records, seeds)
    common = verification["common_settings"]
    if sha256(Path(common["embedding_path"])) != common["embedding_sha256"]:
        raise ValueError("GloVe source changed after training")
    for split, expected in common["data_sha256"].items():
        if sha256(ROOT / "data" / f"{split}.csv") != expected:
            raise ValueError(f"Data changed after training: {split}")
    protocol = json.loads((output / "protocol.json").read_text())
    selection = json.loads((output / "selection.json").read_text())
    environment = json.loads((output / "experiment.json").read_text()).get("environment", {})
    if not str(common["device"]).startswith("cuda") or not environment.get("device_name"):
        raise ValueError("CUDA hardware metadata is missing")
    baseline = json.loads((output / "baseline_reproduction.json").read_text())
    if baseline.get("all_exactly_reproduced") is not True:
        raise ValueError("The newly trained baseline did not exactly reproduce the previous control")
    verification.update({"hardware": {"environment": environment, "execution": protocol.get("execution")}, "baseline_reproduction": baseline})
    decisions, ranking = audit_selection(records, selection, seeds)
    verification["validation_only_ranking_verified"] = ranking
    assets = json.loads((output / "source_assets.json").read_text()) if (output / "source_assets.json").is_file() else None
    return records, protocol, selection, verification, decisions, hashes, assets


def make_figures(records, decisions, tables, output, seeds):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    summaries = {row["config_id"]: row for row in tables["summary"]}
    matrices = [np.array([[summaries[f"lstm{layers}_fc{fc}"][f"{endpoint}_test_accuracy_mean"] * 100 for fc in (1, 2)] for layers in (1, 2)]) for endpoint in ("early_stop", "fixed15")]
    low, high = min(matrix.min() for matrix in matrices) - 1, max(matrix.max() for matrix in matrices) + 1
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8), layout="constrained")
    for ax, endpoint, matrix, title in zip(axes[:2], ("early_stop", "fixed15"), matrices, ("BCE early-stop restored", "Epoch 15")):
        image = ax.imshow(matrix, cmap="Blues", vmin=low, vmax=high)
        for i, layers in enumerate((1, 2)):
            for j, fc in enumerate((1, 2)):
                sd = summaries[f"lstm{layers}_fc{fc}"][f"{endpoint}_test_accuracy_std"] * 100
                ax.text(j, i, f"{matrix[i,j]:.2f}%\n± {sd:.2f}", ha="center", va="center", fontsize=15, color="white" if matrix[i,j] > (low + high) / 2 else "#172C3D")
        ax.set(xticks=(0, 1), xticklabels=("1 FC", "2 FC"), yticks=(0, 1), yticklabels=("1 LSTM", "2 LSTM"), xlabel="Classifier depth", ylabel="Recurrent depth", title=title)
    fig.colorbar(image, ax=list(axes[:2]), shrink=.8, label="Test accuracy (%)")
    names, x = list(FACTORS), np.arange(4)
    embedding = np.array([summaries[name]["embedding_params"] for name in names]) / 1e6
    rest = np.array([summaries[name]["non_embedding_params"] for name in names]) / 1e6
    axes[2].bar(x, embedding, color="#BBBBBB", label="Embedding", width=.65)
    axes[2].bar(x, rest, bottom=embedding, color="#4477AA", label="Encoder + classifier", width=.65)
    for i, total in enumerate(embedding + rest):
        axes[2].text(i, total + .04, f"{total:.3f}M", ha="center", fontsize=9)
    axes[2].set(xticks=x, xticklabels=[f"L{FACTORS[name][0]} / FC{FACTORS[name][1]}" for name in names], ylabel="Trainable parameters (millions)", ylim=(0, 3.4), title="Parameter count")
    axes[2].tick_params(axis="x", labelrotation=20)
    axes[2].legend(frameon=False, fontsize=9)
    fig.suptitle("Hidden-128 depth ablation | test accuracy mean ± sample SD across three seeds", fontsize=13)
    for extension in ("png", "pdf"):
        fig.savefig(figures / f"depth_endpoints_and_parameters.{extension}", dpi=180)
    plt.close(fig)
    colors = {"train": "#228833", "val": "#4477AA", "test": "#AA3377"}
    fig, axes = plt.subplots(2, 4, figsize=(17, 8.1), sharey="row", layout="constrained")
    epochs = np.arange(1, 16)
    for column, (name, (layers, fc)) in enumerate(FACTORS.items()):
        selected = [decisions[(name, seed)]["selected_epoch"] for seed in seeds]
        stopped = [decisions[(name, seed)]["stop_epoch"] for seed in seeds]
        for row_index, suffix, scale in ((0, "accuracy", 100), (1, "loss", 1)):
            ax = axes[row_index, column]
            for split in ("train", "val", "test"):
                values = np.array([[float(row[f"{split}_{suffix}"]) * scale for row in (records[(name, seed)]["epochs"] if split == "test" else records[(name, seed)]["history"])] for seed in seeds])
                mean, sd = values.mean(axis=0), values.std(axis=0, ddof=1)
                ax.plot(epochs, mean, color=colors[split], label=split.title(), linewidth=2, linestyle=":" if split == "test" else "-")
                ax.fill_between(epochs, mean - sd, mean + sd, color=colors[split], alpha=.1)
            for seed, epoch in zip(seeds, selected):
                ax.scatter(epoch, float(records[(name, seed)]["history"][epoch - 1][f"val_{suffix}"]) * scale, facecolors="white", edgecolors=colors["val"], s=35, zorder=4)
            ax.set(xlabel="Epoch", xticks=(1, 5, 10, 15))
            if column == 0:
                ax.set_ylabel("Accuracy (%)" if scale == 100 else "BCE")
            ax.grid(axis="y", alpha=.15)
            if row_index == 0:
                ax.set_title(f"{layers} LSTM / {fc} FC\nRestored {selected}; stopped {stopped}", fontsize=10)
    axes[0, 0].legend(frameon=False)
    fig.suptitle("Complete 15-epoch diagnostic trajectories | means ± sample SD\nOpen circles: BCE-selected restored validation checkpoints; all twelve models trained afresh", fontsize=13)
    for extension in ("png", "pdf"):
        fig.savefig(figures / f"epoch_curves.{extension}", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/depth_h128")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    args = parser.parse_args()
    if len(args.seeds) != 3 or len(set(args.seeds)) != 3:
        parser.error("Declare exactly three distinct seeds")
    output, seeds = args.output_dir.resolve(), tuple(args.seeds)
    records, protocol, selection, verification, decisions, hashes, assets = load_records(output, seeds)
    tables = summarize(records, decisions, seeds)
    for name, rows in tables.items():
        write_csv(output / f"{name}.csv", rows)
    report = {"study": "Hidden-128 2x2 LSTM and classifier depth ablation", "seeds": list(seeds), "primary_policy": "Validation-BCE patience-3 stopping replay with restored checkpoint", "comparison_endpoint": "Epoch 15", "selection": selection, "verification": verification, "summary": tables["summary"], "effects": tables["effects"], "source_assets": assets, "protocol": protocol, "run_source_sha256": hashes,
              "limitations": ["All twelve models were trained afresh; the one-LSTM/one-FC baseline exactly reproduces the earlier control.", "All 15 epochs were executed for diagnostic trajectories; the predeclared validation-only stopping policy was replayed and realizes no compute savings here.", "Three seeds on a previously reused test set; descriptive exploratory contrasts, with seed SD rather than confidence intervals.", "Two FC layers mean Linear(H,H), ReLU, Linear(H,1); the embedding table is unchanged.", "Single-factor and interaction differences are paired within seeds and endpoints.", "Equal epochs and updates do not equalize parameters, FLOPs or runtime."]}
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    make_figures(records, decisions, tables, output, seeds)
    print(json.dumps({"output": str(output), "selected_config_id": selection["selected_config_id"], "summary": tables["summary"], "effects": tables["effects"]}, indent=2))


if __name__ == "__main__":
    main()
