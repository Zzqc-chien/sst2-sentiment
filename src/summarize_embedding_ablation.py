"""Summarize the four evaluated, matched embedding/pooling pilot runs.

Run after training and deferred evaluation:
    python src/summarize_embedding_ablation.py --output-dir results/pretrained_pooling_seed42

The final epoch is primary; best-validation checkpoint metrics are a supplement.
This script never chooses a configuration from test results.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CONFIG_IDS = ("random_last", "glove_last", "random_mean", "glove_mean")
EXPECTED = {
    "random_last": ("random", "last"), "glove_last": ("glove", "last"),
    "random_mean": ("random", "mean"), "glove_mean": ("glove", "mean"),
}
PAIRS = (
    ("pretrained_at_last", "random_last", "glove_last"),
    ("pretrained_at_mean", "random_mean", "glove_mean"),
    ("mean_at_random", "random_last", "random_mean"),
    ("mean_at_glove", "glove_last", "glove_mean"),
    ("combined_vs_random_last", "random_last", "glove_mean"),
)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    fields = list(dict.fromkeys(field for row in rows for field in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_runs(output, seed):
    records = {}
    source_hashes = {}
    for config_id in CONFIG_IDS:
        run_dir = output / "runs" / f"{config_id}_seed{seed}"
        required = ("config.json", "metrics.json", "history.csv", "predictions_final.csv")
        missing = [name for name in required if not (run_dir / name).is_file()]
        if missing:
            raise ValueError(f"{run_dir}: missing {', '.join(missing)}; finish all runs and evaluation first")
        config = json.loads((run_dir / "config.json").read_text())
        metrics = json.loads((run_dir / "metrics.json").read_text())
        history = read_csv(run_dir / "history.csv")
        if not metrics.get("training_complete") or not metrics.get("test_evaluated"):
            raise ValueError(f"{config_id}: incomplete training or test evaluation")
        if config["config_id"] != config_id or config["seed"] != seed:
            raise ValueError(f"{config_id}: inconsistent run identity")
        embedding_source, pooling = EXPECTED[config_id]
        if config.get("embedding_source", "random") != embedding_source or config.get("pooling", "last") != pooling:
            raise ValueError(f"{config_id}: unexpected embedding/pooling condition")
        if metrics["primary_endpoint"] != "final_epoch" or config.get("early_stopping", True):
            raise ValueError("Pilot summary requires fixed-budget final-epoch primary results")
        if len(history) != config["max_epochs"] or int(history[-1]["epoch"]) != metrics["final_epoch"]:
            raise ValueError(f"{config_id}: history does not cover all declared epochs")
        for name, key in (("val_accuracy", "final_val_accuracy"), ("val_loss", "final_val_loss")):
            if not np.isclose(float(history[-1][name]), metrics[key], atol=1e-12, rtol=0):
                raise ValueError(f"{config_id}: final history differs from metrics for {name}")
        records[config_id] = {"run_dir": run_dir, "config": config, "metrics": metrics,
                              "history": history, "predictions": read_csv(run_dir / "predictions_final.csv")}
        source_hashes[config_id] = {name: sha256(run_dir / name) for name in required}
    common_fields = ("seed", "kind", "hidden_size", "dropout", "embedding_dim", "max_epochs",
                     "batch_size", "learning_rate", "optimizer", "optimizer_weight_decay",
                     "regularization", "reg_lambda", "vocab_sha256", "data_sha256",
                     "max_length", "vocab_min_freq", "max_vocab", "vocab_size",
                     "trainable_embeddings", "clip_grad_norm", "num_layers", "bidirectional",
                     "device", "num_threads", "early_stopping", "primary_endpoint")
    first = records[CONFIG_IDS[0]]["config"]
    for field in common_fields:
        values = [run["config"].get(field) for run in records.values()]
        if any(value != values[0] for value in values[1:]):
            raise ValueError(f"Unmatched experiment setting: {field}: {values}")
    if first.get("kind") != "lstm" or first.get("embedding_dim") != 100:
        raise ValueError("This report describes the 100-dimensional LSTM pilot")
    for left, right in (("random_last", "random_mean"), ("glove_last", "glove_mean")):
        if records[left]["metrics"]["initial_embedding_sha256"] != records[right]["metrics"]["initial_embedding_sha256"]:
            raise ValueError(f"Pooling comparison did not share initial embeddings: {left}, {right}")
    # The trainer may expose this additional audit; verify it whenever available.
    for key in ("initial_non_embedding_sha256", "initial_encoder_sha256", "initial_classifier_sha256"):
        values = [run["metrics"].get(key) for run in records.values()]
        if any(value is not None for value in values) and len(set(values)) != 1:
            raise ValueError(f"Recurrent/classifier initializations differ: {key}")
    common = {key: first.get(key) for key in common_fields}
    trainability = [run["metrics"].get("embedding_metadata", {}).get("trainable")
                    for run in records.values()]
    if any(not isinstance(value, bool) for value in trainability) or len(set(trainability)) != 1:
        raise ValueError("Embedding trainability is missing or unmatched across conditions")
    common["trainable_embeddings"] = trainability[0]
    return records, common, source_hashes


def embedding_metadata(run):
    for owner in (run["metrics"], run["config"]):
        for key in ("embedding_metadata", "pretrained_embedding", "pretrained_metadata"):
            if isinstance(owner.get(key), dict):
                return owner[key]
    return {}


def summarize(records):
    rows = []
    for config_id in CONFIG_IDS:
        run = records[config_id]
        config, metrics, final = run["config"], run["metrics"], run["history"][-1]
        row = {"config_id": config_id, "seed": config["seed"],
               "embedding_source": config["embedding_source"], "pooling": config["pooling"],
               "embedding_dim": config["embedding_dim"], "train_accuracy": float(final["train_accuracy"]),
               "train_loss": float(final["train_loss"])}
        for key in ("final_val_accuracy", "final_val_loss", "test_accuracy", "test_loss",
                    "test_negation_accuracy", "test_no_negation_accuracy", "best_epoch",
                    "best_val_accuracy", "best_val_loss", "best_checkpoint_test_accuracy",
                    "best_checkpoint_test_loss", "total_params", "non_embedding_params",
                    "embedding_params", "trainable_params", "optimizer_steps", "epochs_trained",
                    "train_seconds", "test_rows", "initial_embedding_sha256",
                    "initial_non_embedding_sha256", "initial_encoder_sha256", "initial_classifier_sha256"):
            if key in metrics:
                row[key] = metrics[key]
        row.update({f"embedding_{key}": value for key, value in embedding_metadata(run).items()
                    if isinstance(value, (str, int, float, bool)) or value is None})
        rows.append(row)
    effects = []
    for effect, control, treatment in PAIRS:
        left, right = records[control]["metrics"], records[treatment]["metrics"]
        effects.append({"effect": effect, "control": control, "treatment": treatment,
                        "val_accuracy_difference_pp": 100 * (right["final_val_accuracy"] - left["final_val_accuracy"]),
                        "test_accuracy_difference_pp": 100 * (right["test_accuracy"] - left["test_accuracy"]),
                        "val_loss_difference": right["final_val_loss"] - left["final_val_loss"],
                        "test_loss_difference": right["test_loss"] - left["test_loss"]})
    interaction = {"effect": "interaction_difference_of_differences", "control": "random/last reference",
                   "treatment": "(glove_mean - random_mean) - (glove_last - random_last)"}
    for metric, output_key, scale in (("final_val_accuracy", "val_accuracy_difference_pp", 100),
                                      ("test_accuracy", "test_accuracy_difference_pp", 100),
                                      ("final_val_loss", "val_loss_difference", 1),
                                      ("test_loss", "test_loss_difference", 1)):
        interaction[output_key] = scale * (
            records["glove_mean"]["metrics"][metric] - records["random_mean"]["metrics"][metric]
            - records["glove_last"]["metrics"][metric] + records["random_last"]["metrics"][metric])
    effects.append(interaction)
    paired = []
    for effect, control, treatment in PAIRS:
        left, right = records[control]["predictions"], records[treatment]["predictions"]
        if len(left) != len(right) or len(left) != records[control]["metrics"]["test_rows"]:
            raise ValueError("Prediction sample counts differ")
        both_correct = both_wrong = improved = regressed = 0
        for a, b in zip(left, right):
            if any(a[key] != b[key] for key in ("row_id", "text", "label")):
                raise ValueError("Prediction rows are not aligned")
            ac, bc = a["pred"] == a["label"], b["pred"] == b["label"]
            both_correct += ac and bc
            both_wrong += not ac and not bc
            improved += not ac and bc
            regressed += ac and not bc
        delta = 100 * (improved - regressed) / len(left)
        expected = 100 * (records[treatment]["metrics"]["test_accuracy"] - records[control]["metrics"]["test_accuracy"])
        if not np.isclose(delta, expected, atol=1e-12, rtol=0):
            raise ValueError("Paired correctness does not reconcile to test-accuracy difference")
        paired.append({"effect": effect, "control": control, "treatment": treatment,
                       "n": len(left), "both_correct": both_correct, "both_wrong": both_wrong,
                       "control_wrong_treatment_correct": improved,
                       "control_correct_treatment_wrong": regressed,
                       "net_additional_correct": improved - regressed,
                       "test_accuracy_difference_pp": delta})
    return rows, effects, paired


def plot(records, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42})
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.7), layout="constrained")
    val = np.array([[records[f"{source}_{pool}"]["metrics"]["final_val_accuracy"] * 100
                     for pool in ("last", "mean")] for source in ("random", "glove")])
    test = np.array([[records[f"{source}_{pool}"]["metrics"]["test_accuracy"] * 100
                      for pool in ("last", "mean")] for source in ("random", "glove")])
    low, high = min(val.min(), test.min()), max(val.max(), test.max())
    for ax, matrix, title in zip(axes, (val, test), ("Validation", "Test")):
        image = ax.imshow(matrix, cmap="Blues", vmin=low - 1, vmax=high + 1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{matrix[i, j]:.2f}%", ha="center", va="center", fontsize=19,
                        color="white" if matrix[i, j] > (low + high) / 2 else "#172C3D")
        ax.set(xticks=(0, 1), xticklabels=("Last hidden state", "Mean pooling"),
               yticks=(0, 1), yticklabels=("Random", "GloVe 6B"),
               title=title, xlabel="Sentence representation", ylabel="Embedding initialization")
    fig.colorbar(image, ax=axes, label="Accuracy (%)", shrink=.8)
    seed = records[CONFIG_IDS[0]]["config"]["seed"]
    final_epoch = records[CONFIG_IDS[0]]["metrics"]["final_epoch"]
    fig.suptitle(f"LSTM embedding × pooling ablation | seed {seed}, epoch {final_epoch}", fontsize=15)
    fig.savefig(figures / "accuracy_ablation.png", dpi=180)
    fig.savefig(figures / "accuracy_ablation.pdf")
    plt.close(fig)

    colors = {"random_last": "#4477AA", "glove_last": "#228833",
              "random_mean": "#AA3377", "glove_mean": "#CCBB44"}
    labels = {"random_last": "Random + last", "glove_last": "GloVe + last",
              "random_mean": "Random + mean", "glove_mean": "GloVe + mean"}
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    for ax, metric, title, scale in (
        (axes[0, 0], "train_accuracy", "Training accuracy", 100),
        (axes[0, 1], "val_accuracy", "Validation accuracy", 100),
        (axes[1, 0], "train_loss", "Training BCE (evaluation mode)", 1),
        (axes[1, 1], "val_loss", "Validation BCE", 1),
    ):
        for config_id in CONFIG_IDS:
            history = records[config_id]["history"]
            ax.plot([int(row["epoch"]) for row in history], [float(row[metric]) * scale for row in history],
                    color=colors[config_id], label=labels[config_id], linewidth=2,
                    linestyle="--" if config_id.endswith("mean") else "-")
        ax.set(title=title, xlabel="Epoch", ylabel="Accuracy (%)" if scale == 100 else "BCE")
        ax.grid(axis="y", alpha=.16)
        ax.set_xticks((1, 5, 10, 15))
        if scale == 100:
            ax.set_ylim(45, 101)
    axes[0, 0].legend(frameon=False, fontsize=10)
    fig.suptitle("Matched 100d LSTM pilot | hidden 128, dropout 0.5, no L1/L2", fontsize=15)
    fig.savefig(figures / "learning_curves.png", dpi=180)
    fig.savefig(figures / "learning_curves.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "pretrained_pooling_seed42")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    records, common, source_hashes = load_runs(output, args.seed)
    rows, effects, paired = summarize(records)
    write_csv(output / "summary.csv", rows)
    write_csv(output / "effects.csv", effects)
    write_csv(output / "paired_correctness.csv", paired)
    report = {
        "study": "Matched LSTM pretrained embedding × mean pooling 2×2 pilot",
        "primary_endpoint": "final_epoch", "seed": args.seed,
        "limitations": ["One training seed; descriptive contrasts, no seed-variation estimates or causal certainty.",
                        "Test set reused from earlier experiments; exploratory follow-up.",
                        "The four conditions were declared before test evaluation; no test-led winner selection.",
                        "Best-validation checkpoint test results are supplemental and do not replace epoch-15 results.",
                        "Fixed train-only vocabulary; pretrained initialization does not reduce the existing UNK rate."],
        "common_settings": common, "summary": rows, "effects": effects,
        "paired_correctness": paired,
        "embedding_metadata": {key: embedding_metadata(run) for key, run in records.items()},
        "source_sha256": source_hashes,
    }
    (output / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    plot(records, output)
    print(json.dumps({"output": str(output), "summary": rows, "effects": effects}, indent=2))


if __name__ == "__main__":
    main()
