"""Export the user-confirmed epoch-15 model without changing historical results.

Requires completed local runs; GitHub carries the exports, while run_final.py
recreates training artifacts independently. Checkpoints are optional local-only
exports and remain ignored by Git.
"""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import shutil
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from epoch_evaluation import replay_early_stopping
from lr_schedule import learning_rate_factor


EXPECTED = {"kind": "lstm", "num_layers": 1, "fc_layers": 1, "hidden_size": 128,
            "embedding_dim": 300, "dropout": .5, "pooling": "last",
            "embedding_source": "glove", "trainable_embeddings": True,
            "embedding_learning_rate": .0003, "learning_rate": .001,
            "regularization": "none", "reg_lambda": 0.0,
            "lr_scheduler": "warmup_cosine", "warmup_ratio": .03, "min_lr_ratio": .01,
            "max_epochs": 15, "early_stopping": False, "save_every_epoch": True}


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_csv(path, rows, fields=None):
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def provenance_path(path):
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def export_predictions(source, destination, test):
    rows = read_csv(source)
    if len(rows) != len(test):
        raise ValueError(f"Prediction row count differs: {source}")
    for index, (prediction, example) in enumerate(zip(rows, test)):
        if (prediction["text"] != example["text"] or int(prediction["label"]) != int(example["label"])
                or int(prediction["pred"]) not in (0, 1)):
            raise ValueError(f"Prediction/label/order mismatch at row {index}: {source}")
        if "prob_positive" in prediction:
            probability = float(prediction["prob_positive"])
            if not math.isfinite(probability) or not 0 <= probability <= 1 or int(prediction["pred"]) != int(probability >= .5):
                raise ValueError(f"Invalid probability at row {index}: {source}")
    write_csv(destination, [{key: row[key] for key in ("text", "label", "pred")} for row in rows])
    return {"source": provenance_path(source), "source_sha256": digest(source),
            "export_sha256": digest(destination), "n": len(rows),
            "test_accuracy": sum(int(row["pred"]) == int(row["label"]) for row in rows) / len(rows)}


def write_inventory(output):
    entries = []
    for path in sorted(Path(output).rglob("*")):
        if path.is_file() and path.name != "inventory.json":
            entries.append({"path": str(path.relative_to(output)), "bytes": path.stat().st_size,
                            "sha256": digest(path),
                            "distribution": "local archive only" if path.suffix == ".pt" else "GitHub and local archive"})
    write_json(Path(output) / "inventory.json", {"self_excluded_from_hashes": True, "files": entries})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=ROOT / "results/warmup_cosine")
    parser.add_argument("--config-id", default="warmup_cosine")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/current_delivery")
    parser.add_argument("--copy-checkpoint", action="store_true")
    args = parser.parse_args()
    source, output = args.source_dir.resolve(), args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    predictions_dir = output / "canonical_preds"
    predictions_dir.mkdir(exist_ok=True)
    test = read_csv(ROOT / "data/test.csv")
    if len(test) != 1821:
        raise ValueError("The delivery requires the original 1,821 test examples")
    endpoint_rows, source_runs, canonical_source = [], [], None
    for seed in (42, 43, 44):
        folder = source / "runs" / f"{args.config_id}_seed{seed}"
        config = json.loads((folder / "config.json").read_text())
        metrics = json.loads((folder / "metrics.json").read_text())
        if any(config.get(key) != value for key, value in EXPECTED.items()):
            raise ValueError(f"Source is not the final confirmed configuration: {folder}")
        if (config["seed"] != seed or config["config_id"] != args.config_id
                or not metrics["training_complete"] or metrics["optimizer_steps"] != 1635
                or metrics["epochs_trained"] != 15 or not metrics["test_evaluated"]
                or config.get("primary_endpoint") != "final_epoch"
                or metrics.get("primary_endpoint") != "final_epoch"):
            raise ValueError(f"Incomplete source run: {folder}")
        for split, expected in config["data_sha256"].items():
            if digest(ROOT / "data" / f"{split}.csv") != expected:
                raise ValueError(f"Source data changed: {split}")
        history, epochs, rates = (read_csv(folder / name) for name in
                                   ("history.csv", "epoch_test_metrics.csv", "lr_history.csv"))
        if ([int(row["epoch"]) for row in history] != list(range(1, 16))
                or [int(row["epoch"]) for row in epochs] != list(range(1, 16)) or len(rates) != 1635):
            raise ValueError("Incomplete epoch or learning-rate history")
        for step, row in enumerate(rates, 1):
            factor = learning_rate_factor(step, 1635, "warmup_cosine", .03, .01)
            if (int(row["step"]) != step or not math.isclose(float(row["embedding_lr"]), .0003 * factor, abs_tol=1e-14)
                    or not math.isclose(float(row["encoder_classifier_lr"]), .001 * factor, abs_tol=1e-14)):
                raise ValueError("Unexpected actual learning-rate schedule")
        decision = replay_early_stopping(history)
        for endpoint, epoch in (("epoch15_primary", 15), ("bce_early_stop_supplement", decision["selected_epoch"])):
            entry = {"seed": seed, "endpoint": endpoint, "checkpoint_epoch": epoch}
            entry.update({key: float(history[epoch - 1][key]) for key in ("train_accuracy", "train_loss", "val_accuracy", "val_loss")})
            entry.update({key: float(epochs[epoch - 1][key]) for key in
                          ("test_accuracy", "test_loss", "test_negation_accuracy", "test_no_negation_accuracy")})
            endpoint_rows.append(entry)
        source_runs.append({"seed": seed, "path": provenance_path(folder),
                            "source_config_sha256": digest(folder / "config.json"),
                            "metrics_sha256": digest(folder / "metrics.json"),
                            "checkpoint_epoch15_sha256": digest(folder / "checkpoint_final.pt"),
                            "initial_embedding_sha256": metrics["initial_embedding_sha256"],
                            "code_sha256": config["code_sha256"], "data_sha256": config["data_sha256"],
                            "vocab_sha256": config["vocab_sha256"]})
        if seed == 42:
            canonical_source = folder
            write_json(output / "metrics_seed42.json", {"role": "Predetermined representative seed 42, epoch 15; not selected by test",
                       **{key: metrics[key] for key in ("seed", "final_epoch", "test_accuracy", "test_loss", "test_negation_accuracy",
                          "test_no_negation_accuracy", "total_params", "embedding_params", "non_embedding_params")}})
    summaries = []
    for endpoint in ("epoch15_primary", "bce_early_stop_supplement"):
        selected = [row for row in endpoint_rows if row["endpoint"] == endpoint]
        row = {"endpoint": endpoint, "n_runs": 3, "seeds": "42;43;44", "total_params": 2362889}
        for key in selected[0]:
            if key not in ("seed", "endpoint"):
                values = [entry[key] for entry in selected]
                row[f"{key}_mean"], row[f"{key}_std"] = statistics.mean(values), statistics.stdev(values)
        summaries.append(row)
    write_csv(output / "summary.csv", summaries)
    write_csv(output / "runs.csv", endpoint_rows)
    config = {key: value for key, value in EXPECTED.items() if key not in ("max_epochs", "early_stopping", "learning_rate")}
    config["embedding_path"] = "data/pretrained/glove.6B.300d.task-vocab.txt"
    write_json(output / "final_config.json", {"final_lstm": config})
    shutil.copyfile(ROOT / "results/experiment_progression.csv", output / "experiment_progression.csv")
    prediction_sources = {
        "nb": ROOT / "results/preds_nb.csv", "lr": ROOT / "results/preds_lr.csv",
        "rnn": ROOT / "results/b_fixed15/runs/rnn_h128_d0_seed42/predictions_final.csv",
        "lstm": canonical_source / "predictions_final.csv"}
    canonical = {name: export_predictions(path, predictions_dir / f"preds_{name}.csv", test)
                 for name, path in prediction_sources.items()}
    shutil.copyfile(canonical_source / "predictions_final.csv", predictions_dir / "lstm_probabilities.csv")
    for name in ("lr_schedule", "epoch_curves"):
        for extension in ("png", "pdf"):
            (output / "figures").mkdir(exist_ok=True)
            shutil.copyfile(source / "figures" / f"{name}.{extension}", output / "figures" / f"{name}.{extension}")
    experiment = json.loads((source / "experiment.json").read_text())
    write_json(output / "provenance.json", {"created_at_utc": datetime.now(timezone.utc).isoformat(),
               "final_configuration_basis": "User-confirmed 1 LSTM / 1 FC warmup-cosine configuration, reported at fixed epoch 15",
               "historical_bce_policy": "The frozen two-schedule BCE early-stop comparison selected fixed_lr; that decision is unchanged",
               "evaluation_scope": "Exploratory development on the repeatedly used original SST-2 test split",
               "source_runs": source_runs, "canonical_predictions": canonical,
               "representative_seed": 42, "representative_epoch": 15,
               "tested_environment": experiment["environment"],
               "embedding_source_sha256": json.loads((canonical_source / "config.json").read_text())["embedding_sha256"],
               "full_glove_source": json.loads((source / "source_assets.json").read_text())["old300"],
               "checkpoint_distribution": "Weights are excluded from GitHub; optional model_seed42.pt is included only in the local delivery archive"})
    if args.copy_checkpoint:
        shutil.copyfile(canonical_source / "checkpoint_final.pt", output / "model_seed42.pt")
    write_inventory(output)
    print(json.dumps({"output": str(output), "summary": summaries, "canonical_predictions": canonical}, indent=2))


if __name__ == "__main__":
    main()
