"""Compare the frozen-GloVe pilot to its existing fine-tuned GloVe control.

Run after the frozen run has completed training and deferred test evaluation:
    python src/summarize_frozen_glove.py --output-dir results/glove_freeze_seed42

No training, checkpoint selection or test-led model selection happens here.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONTROL = ROOT / "results/pretrained_pooling_seed42/runs/glove_last_seed42"
COMMON_FIELDS = (
    "seed", "kind", "hidden_size", "dropout", "embedding_dim", "embedding_source", "pooling",
    "max_epochs", "batch_size", "learning_rate", "optimizer", "optimizer_weight_decay",
    "regularization", "reg_lambda", "vocab_sha256", "vocab_size", "data_sha256",
    "effective_rows", "max_length", "vocab_min_freq", "max_vocab", "clip_grad_norm",
    "num_layers", "bidirectional", "device", "num_threads", "early_stopping", "primary_endpoint",
)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_run(path):
    names = ("config.json", "metrics.json", "history.csv", "predictions_final.csv")
    missing = [name for name in names if not (path / name).is_file()]
    if missing:
        raise ValueError(f"{path}: missing {', '.join(missing)}; finish training and evaluation first")
    config = json.loads((path / "config.json").read_text())
    metrics = json.loads((path / "metrics.json").read_text())
    history = read_csv(path / "history.csv")
    if not metrics.get("training_complete") or not metrics.get("test_evaluated"):
        raise ValueError(f"{path}: training or evaluation is incomplete")
    if config.get("primary_endpoint") != "final_epoch" or config.get("early_stopping", True):
        raise ValueError("Both runs must use final-epoch primary results without early stopping")
    if len(history) != config["max_epochs"] or int(history[-1]["epoch"]) != metrics["final_epoch"]:
        raise ValueError(f"{path}: incomplete or inconsistent epoch history")
    for field, key in (("val_accuracy", "final_val_accuracy"), ("val_loss", "final_val_loss")):
        if not np.isclose(float(history[-1][field]), metrics[key], atol=1e-12, rtol=0):
            raise ValueError(f"{path}: history and final metrics differ for {field}")
    if not np.isclose(metrics["test_accuracy"], metrics["final_checkpoint_test_accuracy"], atol=1e-12, rtol=0):
        raise ValueError(f"{path}: primary test results are not from the final checkpoint")
    metadata = metrics.get("embedding_metadata", {})
    trainable = config.get("trainable_embeddings", metadata.get("trainable"))
    if not isinstance(trainable, bool) or metadata.get("trainable", trainable) != trainable:
        raise ValueError(f"{path}: missing or contradictory embedding trainability metadata")
    return {"path": path, "config": config, "metrics": metrics, "history": history,
            "predictions": read_csv(path / "predictions_final.csv"), "embedding_metadata": metadata,
            "trainable_embeddings": trainable,
            "source_sha256": {name: sha256(path / name) for name in names}}


def validate_comparison(control, frozen):
    common = {}
    for field in COMMON_FIELDS:
        left, right = control["config"].get(field), frozen["config"].get(field)
        if left != right:
            raise ValueError(f"Unmatched {field}: fine-tuned={left!r}, frozen={right!r}")
        common[field] = left
    for field, expected in (("kind", "lstm"), ("embedding_dim", 100), ("embedding_source", "glove"),
                            ("pooling", "last"), ("max_epochs", 15)):
        if common[field] != expected:
            raise ValueError(f"This report expects {field}={expected!r}")
    if not control["trainable_embeddings"] or frozen["trainable_embeddings"]:
        raise ValueError("Expected an existing fine-tuned control and a new frozen-embedding run")
    left, right = control["metrics"], frozen["metrics"]
    checks = {}
    for field in ("initial_embedding_sha256", "initial_encoder_sha256", "initial_classifier_sha256"):
        if not left.get(field) or left[field] != right.get(field):
            raise ValueError(f"Initial model weights differ or are unrecorded: {field}")
        checks[f"matching_{field}"] = left[field]
    for field in ("total_params", "embedding_params", "non_embedding_params", "optimizer_steps", "epochs_trained", "test_rows"):
        if left.get(field) != right.get(field):
            raise ValueError(f"Parameter counts or training/evaluation budget differ: {field}")
    source_left = control["embedding_metadata"].get("source_sha256")
    source_right = frozen["embedding_metadata"].get("source_sha256")
    if not source_left or source_left != source_right:
        raise ValueError("GloVe source hashes do not match")
    for run in (control, frozen):
        if run["config"].get("embedding_sha256") != source_left:
            raise ValueError("Configured GloVe source hash differs from loaded source metadata")
    checks["matching_glove_source_sha256"] = source_left
    for split, expected in common["data_sha256"].items():
        if sha256(ROOT / "data" / f"{split}.csv") != expected:
            raise ValueError(f"Current dataset differs from the recorded data: {split}")
    if right.get("embedding_unchanged") is not True:
        raise ValueError("Frozen run does not explicitly certify unchanged embedding weights")
    if right.get("final_embedding_sha256") != right["initial_embedding_sha256"]:
        raise ValueError("Frozen embedding tensor changed during training")
    checks["frozen_embedding_unchanged"] = True
    control_trainable = left.get("trainable_params", left["total_params"])
    frozen_trainable = right.get("trainable_params")
    if frozen_trainable is None or control_trainable - frozen_trainable != left["embedding_params"]:
        raise ValueError("Trainable parameter reduction does not equal the embedding parameter count")
    if right.get("embedding_trainable_params") != 0:
        raise ValueError("Frozen run still reports trainable embedding parameters")
    if frozen_trainable != right["non_embedding_params"]:
        raise ValueError("Frozen run should train exactly the recurrent and classifier parameters")
    checks.update({"trainable_parameter_reduction": control_trainable - frozen_trainable,
                   "control_trainable_params": control_trainable,
                   "frozen_trainable_params": frozen_trainable,
                   "control_trainable_count_inferred_from_total": "trainable_params" not in left,
                   "control_reused_without_retraining": True})
    return common, checks


def summarize(control, frozen, checks):
    rows = []
    for condition, run in (("fine_tuned", control), ("frozen", frozen)):
        config, metrics, final = run["config"], run["metrics"], run["history"][-1]
        row = {"condition": condition, "config_id": config["config_id"], "seed": config["seed"],
               "trainable_embeddings": run["trainable_embeddings"],
               "train_accuracy": float(final["train_accuracy"]), "train_loss": float(final["train_loss"]),
               "trainable_params": checks[f"{'control' if condition == 'fine_tuned' else 'frozen'}_trainable_params"]}
        for field in ("final_val_accuracy", "final_val_loss", "test_accuracy", "test_loss",
                      "test_negation_accuracy", "test_no_negation_accuracy", "best_epoch", "best_val_accuracy",
                      "best_val_loss", "best_checkpoint_test_accuracy", "best_checkpoint_test_loss",
                      "total_params", "embedding_params", "non_embedding_params", "embedding_trainable_params",
                      "optimizer_steps", "epochs_trained", "train_seconds", "test_rows",
                      "initial_embedding_sha256", "final_embedding_sha256", "embedding_unchanged",
                      "initial_encoder_sha256", "initial_classifier_sha256"):
            if field in metrics:
                row[field] = metrics[field]
        rows.append(row)
    left, right = control["predictions"], frozen["predictions"]
    if len(left) != len(right) or len(left) != control["metrics"]["test_rows"]:
        raise ValueError("Test prediction sample counts differ")
    both_correct = both_wrong = improved = regressed = 0
    for a, b in zip(left, right):
        if any(a[key] != b[key] for key in ("row_id", "text", "label")):
            raise ValueError("Fine-tuned/frozen prediction row identities do not align")
        ac, bc = a["pred"] == a["label"], b["pred"] == b["label"]
        both_correct += ac and bc
        both_wrong += not ac and not bc
        improved += not ac and bc
        regressed += ac and not bc
    a, b = control["metrics"], frozen["metrics"]
    effect = {"effect": "frozen_minus_fine_tuned", "control": "fine_tuned", "treatment": "frozen",
              "val_accuracy_difference_pp": 100 * (b["final_val_accuracy"] - a["final_val_accuracy"]),
              "test_accuracy_difference_pp": 100 * (b["test_accuracy"] - a["test_accuracy"]),
              "val_loss_difference": b["final_val_loss"] - a["final_val_loss"],
              "test_loss_difference": b["test_loss"] - a["test_loss"],
              "n": len(left), "both_correct": both_correct, "both_wrong": both_wrong,
              "fine_tuned_wrong_frozen_correct": improved, "fine_tuned_correct_frozen_wrong": regressed,
              "net_additional_correct": improved - regressed,
              "best_checkpoint_test_difference_pp_supplement":
                  100 * (b["best_checkpoint_test_accuracy"] - a["best_checkpoint_test_accuracy"])}
    if not np.isclose(effect["test_accuracy_difference_pp"], 100 * (improved - regressed) / len(left), atol=1e-12, rtol=0):
        raise ValueError("Paired correctness does not reconcile to the test-accuracy difference")
    return rows, effect


def make_figures(control, frozen, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42})
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    colors = ("#228833", "#4477AA")
    labels = ("Fine-tuned GloVe", "Frozen GloVe")
    runs = (control, frozen)
    fig, ax = plt.subplots(figsize=(8.2, 5), layout="constrained")
    x = np.arange(2)
    for offset, metric, label, color in ((-.18, "final_val_accuracy", "Validation", "#4477AA"),
                                         (.18, "test_accuracy", "Test", "#228833")):
        values = [run["metrics"][metric] * 100 for run in runs]
        ax.bar(x + offset, values, width=.32, label=label, color=color)
        for center, value in zip(x + offset, values):
            ax.text(center, value + .8, f"{value:.2f}%", ha="center", va="bottom")
    ax.set(xticks=x, xticklabels=labels, ylim=(0, 100), ylabel="Accuracy (%)",
           title=f"GloVe trainability ablation | seed {control['config']['seed']}, epoch 15")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="y", alpha=.15)
    fig.savefig(figures / "frozen_vs_fine_tuned.png", dpi=180)
    fig.savefig(figures / "frozen_vs_fine_tuned.pdf")
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.8), layout="constrained")
    for ax, metric, title, scale in (
        (axes[0, 0], "train_accuracy", "Training accuracy", 100),
        (axes[0, 1], "val_accuracy", "Validation accuracy", 100),
        (axes[1, 0], "train_loss", "Training BCE (evaluation mode)", 1),
        (axes[1, 1], "val_loss", "Validation BCE", 1),
    ):
        for run, label, color in zip(runs, labels, colors):
            history = run["history"]
            ax.plot([int(row["epoch"]) for row in history], [float(row[metric]) * scale for row in history],
                    label=label, color=color, linewidth=2,
                    linestyle="--" if not run["trainable_embeddings"] else "-")
        ax.set(title=title, xlabel="Epoch", ylabel="Accuracy (%)" if scale == 100 else "BCE")
        ax.set_xticks((1, 5, 10, 15))
        ax.grid(axis="y", alpha=.15)
        if scale == 100:
            lowest = min(float(row[metric]) * 100 for run in runs for row in run["history"])
            ax.set_ylim(min(50, lowest - 2), 101)
    axes[0, 0].legend(frameon=False)
    fig.suptitle("100d GloVe + last-state LSTM | hidden 128, dropout 0.5, no L1/L2", fontsize=14)
    fig.savefig(figures / "learning_curves.png", dpi=180)
    fig.savefig(figures / "learning_curves.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/glove_freeze_seed42")
    parser.add_argument("--control-run", type=Path, default=DEFAULT_CONTROL)
    parser.add_argument("--frozen-run", type=Path)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    frozen_path = args.frozen_run or output / "runs/glove_last_frozen_seed42"
    control, frozen = read_run(args.control_run.resolve()), read_run(frozen_path.resolve())
    common, checks = validate_comparison(control, frozen)
    rows, effect = summarize(control, frozen, checks)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "summary.csv", rows)
    write_csv(output / "effects.csv", [effect])
    report = {
        "study": "Frozen versus fine-tuned GloVe last-state LSTM pilot",
        "primary_endpoint": "epoch-15 final checkpoint",
        "secondary_endpoint": "Best-validation checkpoint; reported separately and never replaces the primary endpoint",
        "seed": common["seed"], "common_settings": common,
        "verification": checks, "summary": rows, "effect": effect,
        "control_run": str(control["path"]), "frozen_run": str(frozen["path"]),
        "embedding_metadata": {"fine_tuned": control["embedding_metadata"], "frozen": frozen["embedding_metadata"]},
        "source_sha256": {"fine_tuned": control["source_sha256"], "frozen": frozen["source_sha256"]},
        "limitations": ["One seed on the previously reused test set; descriptive exploratory comparison.",
                        "The fine-tuned control is reused, without retraining or test-led hyperparameter changes.",
                        "Entire embedding matrix frozen, including unmatched random rows and UNK; vocabulary unchanged.",
                        "Equal epochs and optimizer steps; different trainable parameter counts are the intended treatment.",
                        "Training times come from separate executions and are descriptive, not a controlled throughput benchmark."],
    }
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    make_figures(control, frozen, output)
    print(json.dumps({"output": str(output), "summary": rows, "effect": effect, "verification": checks}, indent=2))


if __name__ == "__main__":
    main()
