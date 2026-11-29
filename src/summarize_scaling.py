"""Audit and summarize the prespecified three-seed GloVe/Dolma scaling study.

Run only after validation-led selection and all deferred test evaluations:
    python src/summarize_scaling.py --output-dir results/dolma_scaling
"""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import socket
import statistics

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
FACTORS = {
    "old100_h128": {"source_asset": "old100", "embedding_dim": 100, "hidden_size": 128},
    "old300_h128": {"source_asset": "old300", "embedding_dim": 300, "hidden_size": 128},
    "dolma300_h128": {"source_asset": "dolma300", "embedding_dim": 300, "hidden_size": 128},
    "dolma300_h256": {"source_asset": "dolma300", "embedding_dim": 300, "hidden_size": 256},
    "dolma300_h512": {"source_asset": "dolma300", "embedding_dim": 300, "hidden_size": 512},
}
CONTRASTS = (
    ("dimension_300_minus_100", "old100_h128", "old300_h128"),
    ("dolma_minus_old_same_dimension", "old300_h128", "dolma300_h128"),
    ("width_256_minus_128", "dolma300_h128", "dolma300_h256"),
    ("width_512_minus_128", "dolma300_h128", "dolma300_h512"),
)
FIXED = {"kind": "lstm", "dropout": .5, "embedding_source": "glove", "pooling": "last",
         "trainable_embeddings": True, "regularization": "none", "reg_lambda": 0.0,
         "max_epochs": 15, "batch_size": 64, "learning_rate": .001,
         "optimizer": "Adam", "optimizer_weight_decay": 0.0,
         "early_stopping": False, "primary_endpoint": "final_epoch"}
COMMON_FIELDS = tuple(FIXED) + (
    "vocab_size", "vocab_sha256", "vocab_min_freq", "max_vocab", "max_length",
    "effective_rows", "data_sha256", "clip_grad_norm", "num_layers", "bidirectional",
    "device", "num_threads",
)
METRICS = ("train_accuracy", "train_loss", "final_val_accuracy", "final_val_loss",
           "test_accuracy", "test_loss", "test_negation_accuracy", "test_no_negation_accuracy",
           "best_val_accuracy", "best_val_loss", "best_epoch", "best_checkpoint_test_accuracy",
           "best_checkpoint_test_loss", "train_seconds", "epoch_seconds_median")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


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


def aggregate(values):
    return {"mean": statistics.mean(values), "std": statistics.stdev(values) if len(values) > 1 else 0.0}


def expected_parameters(vocab_size, dimension, hidden):
    embedding = vocab_size * dimension
    recurrent = 4 * hidden * (dimension + hidden) + 8 * hidden
    non_embedding = recurrent + hidden + 1
    return {"embedding_params": embedding, "non_embedding_params": non_embedding,
            "total_params": embedding + non_embedding}


def validate_run_records(records, assets, seeds):
    """Validate scientific pairing without consulting any test-based ranking."""
    expected = {(config_id, seed) for config_id in FACTORS for seed in seeds}
    if set(records) != expected:
        raise ValueError(f"Incomplete run registry: missing {sorted(expected - set(records))}, extra {sorted(set(records) - expected)}")
    common = None
    source_hashes = {}
    for (config_id, seed), run in records.items():
        config, metrics = run["config"], run["metrics"]
        factor = FACTORS[config_id]
        if config.get("config_id") != config_id or config.get("seed") != seed:
            raise ValueError("Run identity differs from its registry key")
        for field, value in FIXED.items():
            if config.get(field) != value:
                raise ValueError(f"{config_id}/{seed}: unexpected fixed setting {field}")
        for field in ("embedding_dim", "hidden_size"):
            if config.get(field) != factor[field]:
                raise ValueError(f"{config_id}/{seed}: incorrect {field}")
        current = {field: config.get(field) for field in COMMON_FIELDS}
        if common is None:
            common = current
        elif current != common:
            mismatches = [field for field in COMMON_FIELDS if current[field] != common[field]]
            raise ValueError(f"Unmatched shared settings: {mismatches}")
        if not str(config.get("device", "")).startswith("cuda"):
            raise ValueError("Scaling study must use the recorded shared CUDA device")
        if not metrics.get("training_complete") or not metrics.get("test_evaluated"):
            raise ValueError(f"{config_id}/{seed}: incomplete training or evaluation")
        if metrics.get("primary_endpoint") != "final_epoch":
            raise ValueError("Primary metrics must use the final checkpoint")
        if metrics.get("epochs_trained") != 15 or metrics.get("final_epoch") != 15 or metrics.get("optimizer_steps") != 1635:
            raise ValueError(f"{config_id}/{seed}: wrong fixed training budget")
        if [int(row["epoch"]) for row in run["history"]] != list(range(1, 16)):
            raise ValueError(f"{config_id}/{seed}: incomplete epoch history")
        for column, key in (("val_accuracy", "final_val_accuracy"), ("val_loss", "final_val_loss")):
            if not np.isclose(float(run["history"][-1][column]), metrics[key], atol=1e-12, rtol=0):
                raise ValueError(f"{config_id}/{seed}: history and metrics disagree for {column}")
        if not np.isclose(metrics["test_accuracy"], metrics["final_checkpoint_test_accuracy"], atol=1e-12, rtol=0):
            raise ValueError("Primary test accuracy is not from the final checkpoint")
        parameters = expected_parameters(config["vocab_size"], factor["embedding_dim"], factor["hidden_size"])
        for field, expected_value in parameters.items():
            if metrics.get(field) != expected_value:
                raise ValueError(f"{config_id}/{seed}: incorrect {field}")
        if metrics.get("trainable_params") != parameters["total_params"]:
            raise ValueError("All parameters must remain trainable in the fine-tuned study")
        metadata = metrics.get("embedding_metadata", {})
        if metadata.get("trainable") is not True:
            raise ValueError("Loaded GloVe embeddings are not marked trainable")
        asset_name = factor["source_asset"]
        asset = assets[asset_name]
        filtered_sha = asset["filtered_sha256"]
        if config.get("embedding_sha256") != filtered_sha or metadata.get("source_sha256") != filtered_sha:
            raise ValueError(f"{config_id}/{seed}: filtered vector source does not match provenance")
        if Path(config["embedding_path"]).resolve() != Path(asset["filtered_path"]).resolve():
            raise ValueError(f"{config_id}/{seed}: source path differs from the selected source asset")
        if asset["dimension"] != factor["embedding_dim"]:
            raise ValueError("Asset vector dimension is incorrect")
        if metadata.get("source_rows") != asset["filtered_rows"]:
            raise ValueError("Loaded filtered rows differ from filtered-source provenance")
        if asset["train_sha256"] != config["data_sha256"]["train"] or asset["vocab_sha256"] != config["vocab_sha256"]:
            raise ValueError("Vector filtering used different training data or a different task vocabulary")
        source_hashes[asset_name] = filtered_sha
    if assets["old100"]["pretraining_tokens"] != assets["old300"]["pretraining_tokens"] or assets["old100"]["source_vocabulary_size"] != assets["old300"]["source_vocabulary_size"]:
        raise ValueError("The dimension contrast must use the same original pretraining corpus/vocabulary")
    for seed in seeds:
        old = records[("old300_h128", seed)]["metrics"]
        dolma = records[("dolma300_h128", seed)]["metrics"]
        for field in ("initial_encoder_sha256", "initial_classifier_sha256"):
            if not old.get(field) or old[field] != dolma.get(field):
                raise ValueError(f"Source comparison has mismatched initial weights: {field}, seed {seed}")
        embeddings = [records[(f"dolma300_h{width}", seed)]["metrics"].get("initial_embedding_sha256")
                      for width in (128, 256, 512)]
        if not embeddings[0] or len(set(embeddings)) != 1:
            raise ValueError(f"Width comparisons do not share initial Dolma embeddings: seed {seed}")
    return {"common_settings": common, "source_filtered_hashes": source_hashes,
            "matched_source_encoder_classifier_initialization": True,
            "matched_dolma_embeddings_across_widths": True, "runs_verified": len(records)}


def summarize_records(records, seeds):
    runs = []
    for config_id, factor in FACTORS.items():
        for seed in seeds:
            run = records[(config_id, seed)]
            metrics = run["metrics"]
            row = {"config_id": config_id, "seed": seed, **factor,
                   "train_accuracy": float(run["history"][-1]["train_accuracy"]),
                   "train_loss": float(run["history"][-1]["train_loss"])}
            for field in METRICS:
                if field not in row:
                    row[field] = metrics[field]
            for field in ("total_params", "non_embedding_params", "embedding_params", "trainable_params",
                          "epochs_trained", "optimizer_steps", "test_rows", "initial_embedding_sha256",
                          "initial_encoder_sha256", "initial_classifier_sha256"):
                row[field] = metrics[field]
            metadata = metrics["embedding_metadata"]
            for field in ("lexical_type_coverage", "matched_lexical_types", "task_lexical_types",
                          "train_token_coverage", "train_retained_token_coverage", "source_rows", "source_sha256"):
                if field in metadata:
                    name = "loaded_filtered_rows" if field == "source_rows" else f"embedding_{field}"
                    row[name] = metadata[field]
            runs.append(row)
    summaries = []
    for config_id, factor in FACTORS.items():
        selected = [row for row in runs if row["config_id"] == config_id]
        summary = {"config_id": config_id, **factor, "n_runs": len(selected)}
        for field in METRICS:
            values = aggregate([row[field] for row in selected])
            summary.update({f"{field}_{stat}": value for stat, value in values.items()})
        for field in ("total_params", "non_embedding_params", "embedding_params", "trainable_params",
                      "epochs_trained", "optimizer_steps", "test_rows"):
            values = {row[field] for row in selected}
            if len(values) != 1:
                raise ValueError(f"Within-configuration inconsistency for {field}")
            summary[field] = selected[0][field]
        summaries.append(summary)
    paired_effects = []
    for effect, control, treatment in CONTRASTS:
        for seed in seeds:
            a, b = records[(control, seed)]["metrics"], records[(treatment, seed)]["metrics"]
            paired_effects.append({"effect": effect, "control": control, "treatment": treatment, "seed": seed,
                                   "val_accuracy_difference_pp": 100 * (b["final_val_accuracy"] - a["final_val_accuracy"]),
                                   "test_accuracy_difference_pp": 100 * (b["test_accuracy"] - a["test_accuracy"]),
                                   "val_loss_difference": b["final_val_loss"] - a["final_val_loss"],
                                   "test_loss_difference": b["test_loss"] - a["test_loss"]})
    effects = []
    for effect, control, treatment in CONTRASTS:
        selected = [row for row in paired_effects if row["effect"] == effect]
        row = {"effect": effect, "control": control, "treatment": treatment, "n_paired_seeds": len(selected)}
        for field in ("val_accuracy_difference_pp", "test_accuracy_difference_pp", "val_loss_difference", "test_loss_difference"):
            row.update({f"{field}_{stat}": value for stat, value in aggregate([r[field] for r in selected]).items()})
        effects.append(row)
    return runs, summaries, paired_effects, effects


def audit_selection(records, selection, seeds):
    if selection.get("test_used") is not False or selection.get("primary_endpoint") != "final_epoch":
        raise ValueError("Recorded selection must explicitly exclude test outcomes and use final validation")
    if selection.get("seeds") != list(seeds):
        raise ValueError("Selection seeds do not match the study")
    ranking = []
    for config_id in FACTORS:
        metrics = [records[(config_id, seed)]["metrics"] for seed in seeds]
        ranking.append({"config_id": config_id, "n_runs": len(seeds),
                        "final_val_accuracy_mean": statistics.mean(row["final_val_accuracy"] for row in metrics),
                        "final_val_loss_mean": statistics.mean(row["final_val_loss"] for row in metrics),
                        "non_embedding_params": metrics[0]["non_embedding_params"],
                        "total_params": metrics[0]["total_params"]})
    ranking.sort(key=lambda row: (-round(row["final_val_accuracy_mean"], 12), row["final_val_loss_mean"],
                                  row["non_embedding_params"], row["config_id"]))
    recorded = selection.get("ranking", [])
    if len(recorded) != len(ranking):
        raise ValueError("Recorded validation ranking is incomplete")
    for expected, actual in zip(ranking, recorded):
        for field in ("config_id", "n_runs", "non_embedding_params", "total_params"):
            if actual.get(field) != expected[field]:
                raise ValueError(f"Recorded validation ranking differs in {field}")
        for field in ("final_val_accuracy_mean", "final_val_loss_mean"):
            if not np.isclose(actual.get(field, np.nan), expected[field], atol=1e-12, rtol=0):
                raise ValueError(f"Recorded validation ranking differs in {field}")
    if selection.get("selected_config_id") != ranking[0]["config_id"]:
        raise ValueError("Selected model does not match the validation-only ranking")
    return ranking


def load_records(output, seeds):
    assets = json.loads((output / "source_assets.json").read_text())
    protocol = json.loads((output / "protocol.json").read_text())
    selection = json.loads((output / "selection.json").read_text())
    experiment = json.loads((output / "experiment.json").read_text())
    records = {}
    file_hashes = {}
    for config_id in FACTORS:
        for seed in seeds:
            run_dir = output / "runs" / f"{config_id}_seed{seed}"
            names = ("config.json", "metrics.json", "history.csv")
            missing = [name for name in names if not (run_dir / name).is_file()]
            if missing:
                raise ValueError(f"{run_dir}: missing {missing}")
            records[(config_id, seed)] = {"config": json.loads((run_dir / "config.json").read_text()),
                                           "metrics": json.loads((run_dir / "metrics.json").read_text()),
                                           "history": read_csv(run_dir / "history.csv")}
            file_hashes[f"{config_id}_seed{seed}"] = {name: sha256(run_dir / name) for name in names}
    audit = validate_run_records(records, assets, seeds)
    for name, asset in assets.items():
        if name not in {factor["source_asset"] for factor in FACTORS.values()}:
            continue
        if sha256(Path(asset["filtered_path"])) != asset["filtered_sha256"]:
            raise ValueError(f"Filtered vector file changed after training: {name}")
    for split, expected in audit["common_settings"]["data_sha256"].items():
        if sha256(ROOT / "data" / f"{split}.csv") != expected:
            raise ValueError(f"Dataset changed after training: {split}")
    environment = experiment.get("environment", {})
    if not str(environment.get("device", "")).startswith("cuda") or not environment.get("device_name"):
        raise ValueError("Shared experiment metadata does not identify the CUDA hardware")
    execution = protocol.get("execution", {})
    if execution.get("device") != audit["common_settings"]["device"]:
        raise ValueError("Protocol execution device differs from the run configuration")
    runtime_job = os.environ.get("SLURM_JOB_ID")
    if runtime_job and (str(execution.get("slurm_job_id")) != runtime_job or execution.get("hostname") != socket.gethostname()):
        raise ValueError("Report execution moved away from the declared Slurm allocation/node")
    baseline_environment = None
    baseline_path = output / "baseline_experiment.json"
    if baseline_path.is_file():
        baseline_environment = json.loads(baseline_path.read_text()).get("environment", {})
        for field in ("device", "device_name", "torch_cuda_version"):
            if baseline_environment.get(field) != environment.get(field):
                raise ValueError(f"Baseline and Dolma hardware metadata differ in {field}")
    audit.update({"hardware": {"experiment_environment": environment,
                               "baseline_experiment_environment": baseline_environment,
                               "protocol_execution": execution},
                  "validation_ranking": audit_selection(records, selection, seeds)})
    return records, assets, protocol, selection, audit, file_hashes


def make_figures(records, summaries, output, seeds):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5,
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    by_id = {row["config_id"]: row for row in summaries}
    source_ids = ("old100_h128", "old300_h128", "dolma300_h128")
    source_labels = ("GloVe 6B · 100d", "GloVe 6B · 300d", "GloVe Dolma · 300d")
    source_colors = ("#4477AA", "#228833", "#AA3377")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    for ax, metric, title in ((axes[0], "final_val_accuracy", "Validation"), (axes[1], "test_accuracy", "Test")):
        means = [by_id[name][f"{metric}_mean"] * 100 for name in source_ids]
        deviations = [by_id[name][f"{metric}_std"] * 100 for name in source_ids]
        ax.bar(range(3), means, yerr=deviations, color=source_colors, width=.58, capsize=4, alpha=.8)
        for i, name in enumerate(source_ids):
            values = [records[(name, seed)]["metrics"][metric] * 100 for seed in seeds]
            ax.scatter(i + np.linspace(-.08, .08, len(seeds)), values, c="#172C3D", s=20, zorder=4)
            ax.text(i, means[i] + deviations[i] + 1.2, f"{means[i]:.2f} ± {deviations[i]:.2f}", ha="center", fontsize=10)
        ax.set(xticks=range(3), xticklabels=source_labels, ylabel="Accuracy (%)", ylim=(0, 100), title=title)
        ax.tick_params(axis="x", labelrotation=12)
        ax.grid(axis="y", alpha=.15)
    fig.suptitle("Embedding source and dimension | LSTM h128, epoch 15\nMean ± sample SD; dots are training seeds", fontsize=14)
    for extension in ("png", "pdf"):
        fig.savefig(figures / f"embedding_comparison.{extension}", dpi=180)
    plt.close(fig)

    width_ids = ("dolma300_h128", "dolma300_h256", "dolma300_h512")
    widths = (128, 256, 512)
    fig, axes = plt.subplots(2, 1, figsize=(9, 8), layout="constrained")
    for metric, label, color, marker in (("final_val_accuracy", "Validation", "#4477AA", "o"),
                                         ("test_accuracy", "Test", "#228833", "s")):
        values = [by_id[name][f"{metric}_mean"] * 100 for name in width_ids]
        errors = [by_id[name][f"{metric}_std"] * 100 for name in width_ids]
        axes[0].errorbar(widths, values, yerr=errors, color=color, marker=marker, capsize=4, linewidth=2, label=label)
    axes[0].set(xlabel="Hidden size", ylabel="Accuracy (%)", xticks=widths, title="Final-epoch accuracy · mean ± sample SD")
    axes[0].legend(frameon=False)
    axes[0].grid(axis="y", alpha=.15)
    embedding = np.array([by_id[name]["embedding_params"] for name in width_ids]) / 1e6
    encoder = np.array([by_id[name]["non_embedding_params"] for name in width_ids]) / 1e6
    x = np.arange(3)
    axes[1].bar(x, embedding, width=.6, color="#BBBBBB", label="Embedding")
    axes[1].bar(x, encoder, bottom=embedding, width=.6, color="#4477AA", label="Encoder + classifier")
    for i, total in enumerate(embedding + encoder):
        axes[1].text(i, total + .05, f"{total:.3f}M", ha="center")
    axes[1].set(xticks=x, xticklabels=widths, xlabel="Hidden size", ylabel="Trainable parameters (millions)",
                ylim=(0, float((embedding + encoder).max()) * 1.2), title="Parameter count")
    axes[1].legend(frameon=False)
    fig.suptitle("GloVe Dolma 300d | LSTM width scaling", fontsize=15)
    for extension in ("png", "pdf"):
        fig.savefig(figures / f"width_scaling.{extension}", dpi=180)
    plt.close(fig)

    colors = dict(zip(FACTORS, ("#4477AA", "#228833", "#AA3377", "#EE7733", "#555555")))
    labels = {"old100_h128": "6B 100d / h128", "old300_h128": "6B 300d / h128",
              "dolma300_h128": "Dolma 300d / h128", "dolma300_h256": "Dolma 300d / h256",
              "dolma300_h512": "Dolma 300d / h512"}
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    for ax, metric, title, scale in (
        (axes[0, 0], "train_accuracy", "Training accuracy", 100),
        (axes[0, 1], "val_accuracy", "Validation accuracy", 100),
        (axes[1, 0], "train_loss", "Training BCE (evaluation mode)", 1),
        (axes[1, 1], "val_loss", "Validation BCE", 1),
    ):
        for config_id in FACTORS:
            values = np.array([[float(row[metric]) * scale for row in records[(config_id, seed)]["history"]] for seed in seeds])
            mean, deviation = values.mean(axis=0), values.std(axis=0, ddof=1)
            epochs = np.arange(1, 16)
            ax.plot(epochs, mean, color=colors[config_id], label=labels[config_id], linewidth=2)
            ax.fill_between(epochs, mean - deviation, mean + deviation, color=colors[config_id], alpha=.10)
        ax.set(title=title, xlabel="Epoch", ylabel="Accuracy (%)" if scale == 100 else "BCE", xticks=(1, 5, 10, 15))
        ax.grid(axis="y", alpha=.15)
    axes[0, 0].legend(frameon=False, fontsize=9)
    fig.suptitle("GloVe / Dolma scaling | means and ±1 sample SD across three seeds", fontsize=14)
    for extension in ("png", "pdf"):
        fig.savefig(figures / f"learning_curves.{extension}", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/dolma_scaling")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    args = parser.parse_args()
    if len(args.seeds) != 3 or len(set(args.seeds)) != 3:
        parser.error("This study requires three distinct declared training seeds")
    output = args.output_dir.resolve()
    seeds = tuple(args.seeds)
    records, assets, protocol, selection, audit, file_hashes = load_records(output, seeds)
    runs, summaries, paired_effects, effects = summarize_records(records, seeds)
    write_csv(output / "runs.csv", runs)
    write_csv(output / "summary.csv", summaries)
    write_csv(output / "paired_seed_effects.csv", paired_effects)
    write_csv(output / "effects.csv", effects)
    report = {
        "study": "GloVe source, embedding dimension and modest LSTM width scaling",
        "seeds": list(seeds), "primary_endpoint": "epoch-15 final checkpoint",
        "secondary_endpoint": "Best-validation checkpoint test metrics are supplemental",
        "selection": selection, "verification": audit, "summary": summaries,
        "paired_seed_effects": paired_effects, "effects": effects,
        "source_assets": assets, "protocol": protocol, "run_source_sha256": file_hashes,
        "source_provenance_note": "Original corpus/token/vocabulary/full-file hashes belong to source_assets. Loaded filtered rows/hash describe a train-vocabulary subset of that source and are not its original vocabulary size.",
        "limitations": ["Three training seeds; SD describes seed variability, not a confidence interval.",
                        "Paired effects compare the same declared seeds and report descriptive mean and sample SD.",
                        "The test set was reused from previous experiments; this is an exploratory follow-up.",
                        "The Dolma-versus-6B source contrast changes the released pretraining resource and corpus together; it does not isolate corpus size alone.",
                        "Configuration selection uses only mean final validation accuracy, validation BCE and parameter count.",
                        "Same epochs and updates control data exposure; wider models have different parameter counts and compute.",
                        "Vocabulary and tokenizer remain fixed; loading new vectors does not itself remove UNK tokens."],
    }
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    make_figures(records, summaries, output, seeds)
    print(json.dumps({"output": str(output), "selected_config_id": selection["selected_config_id"],
                      "summary": summaries, "effects": effects}, indent=2))


if __name__ == "__main__":
    main()
