"""Reproduce the user-confirmed final model without historical experiment runs.

    python src/run_final.py --embedding-path data/pretrained/glove.6B.300d.txt

Requires the three SST-2 CSVs and a local GloVe 6B 300d text file. A train-only
vocabulary-filtered copy with unchanged vector values is also accepted. Every
requested seed trains all 15 epochs; validation-BCE stopping is a supplement.
"""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

import pandas as pd
import torch

from epoch_evaluation import evaluate_epoch_checkpoints, replay_early_stopping
from train_neural import DATA_DIR, ROOT, hash_file, hash_json, validate_frame, write_json


CONFIG_ID = "final_lstm"
FINAL_CONFIG = {
    "kind": "lstm", "hidden_size": 128, "num_layers": 1, "fc_layers": 1,
    "embedding_dim": 300, "embedding_source": "glove", "trainable_embeddings": True,
    "pooling": "last", "dropout": .5, "regularization": "none", "reg_lambda": 0.0,
    "embedding_learning_rate": .0003, "lr_scheduler": "warmup_cosine",
    "warmup_ratio": .03, "min_lr_ratio": .01, "save_every_epoch": True,
}
RULE = {"monitor": "val_loss", "patience": 3, "min_delta": 0.0, "restore_best": True}
ENDPOINTS = ("final_epoch", "validation_bce_early_stop")


def source_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_history(directory):
    with (Path(directory) / "history.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 15 or [int(row["epoch"]) for row in rows] != list(range(1, 16)):
        raise ValueError(f"Expected 15 ordered epochs: {directory}")
    return rows


def validation_decisions(output, seeds):
    """Record the single frozen configuration's stopping epochs, using no test data."""
    decisions = []
    required = {**FINAL_CONFIG, "learning_rate": .001, "max_epochs": 15,
                "early_stopping": False, "primary_endpoint": "final_epoch"}
    for seed in seeds:
        directory = Path(output) / "runs" / f"{CONFIG_ID}_seed{seed}"
        config = json.loads((directory / "config.json").read_text())
        metrics = json.loads((directory / "training_metrics.json").read_text())
        if (config.get("config_id") != CONFIG_ID or config.get("seed") != seed
                or metrics.get("config_id") != CONFIG_ID or metrics.get("seed") != seed):
            raise ValueError(f"Mismatched final-model run identity: {directory}")
        if any(config.get(key) != value for key, value in required.items()):
            raise ValueError(f"Final configuration differs from the user-confirmed settings: {directory}")
        if (metrics.get("training_complete") is not True or metrics.get("epochs_trained") != 15
                or metrics.get("final_epoch") != 15 or metrics.get("optimizer_steps") != 1635
                or metrics.get("planned_total_steps") != 1635 or metrics.get("warmup_steps") != 50
                or metrics.get("config_fingerprint") != hash_json(config)):
            raise ValueError(f"Incomplete or mismatched final-model training: {directory}")
        if any(not (directory / f"checkpoint_epoch_{epoch:02d}.pt").is_file()
               for epoch in range(1, 16)):
            raise ValueError(f"Missing final-model epoch checkpoint: {directory}")
        decisions.append({"config_id": CONFIG_ID, "seed": seed,
                          **replay_early_stopping(read_history(directory), RULE["patience"])})
    return {"selected_config_id": CONFIG_ID, "configuration_selection": "User-confirmed fixed configuration; no search",
            "primary_endpoint": "final_epoch", "secondary_endpoint": "validation_bce_early_stop",
            "rule": RULE, "test_used": False, "seeds": list(seeds), "per_run": decisions,
            "seed_policy": "Report every requested seed; never select seeds using test performance"}


def summarize_final(output, selection, epoch_metrics):
    """Describe both declared endpoints without choosing from their test scores."""
    runs = []
    for decision in selection["per_run"]:
        seed = decision["seed"]
        history = read_history(Path(output) / "runs" / f"{CONFIG_ID}_seed{seed}")
        by_epoch = {int(row["epoch"]): row for row in epoch_metrics[seed]}
        if set(by_epoch) != set(range(1, 16)) or len(epoch_metrics[seed]) != 15:
            raise ValueError(f"Expected all 15 test-curve rows: seed {seed}")
        for endpoint, epoch in (("final_epoch", 15),
                                ("validation_bce_early_stop", decision["selected_epoch"])):
            trained, tested = history[epoch - 1], by_epoch[epoch]
            runs.append({"config_id": CONFIG_ID, "seed": seed, "endpoint": endpoint,
                         "is_primary": endpoint == "final_epoch", "epoch": epoch,
                         "replayed_stop_epoch": decision["stop_epoch"],
                         "train_accuracy": float(trained["train_accuracy"]),
                         "train_loss": float(trained["train_loss"]),
                         "val_accuracy": float(trained["val_accuracy"]),
                         "val_loss": float(trained["val_loss"]),
                         **{key: tested[key] for key in ("test_accuracy", "test_loss", "n")}})
    summaries = []
    for endpoint in ENDPOINTS:
        selected = [row for row in runs if row["endpoint"] == endpoint]
        row = {"config_id": CONFIG_ID, "endpoint": endpoint,
               "is_primary": endpoint == "final_epoch", "n_runs": len(selected)}
        for field in ("epoch", "replayed_stop_epoch", "train_accuracy", "train_loss",
                      "val_accuracy", "val_loss", "test_accuracy", "test_loss"):
            values = [item[field] for item in selected]
            row[f"{field}_mean"] = statistics.mean(values)
            row[f"{field}_std"] = statistics.stdev(values) if len(values) > 1 else 0.0
        summaries.append(row)
    for filename, rows in (("runs.csv", runs), ("summary.csv", summaries)):
        with (Path(output) / filename).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embedding-path", type=Path, required=True,
                        help="Local GloVe 6B 300d text vectors, complete or train-vocabulary-filtered")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/final_repro")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()
    if args.num_threads < 1 or any(seed < 0 or seed >= 2**32 for seed in args.seeds):
        parser.error("Threads must be positive; seeds must satisfy 0 <= seed < 2**32")
    seeds = list(dict.fromkeys(args.seeds))
    embedding_path = args.embedding_path.expanduser().resolve()
    if not embedding_path.is_file():
        parser.error(f"Pretrained text vectors do not exist: {embedding_path}")
    for split in ("train", "validation", "test"):
        if not (Path(DATA_DIR) / f"{split}.csv").is_file():
            parser.error(f"Missing data/{split}.csv; first run src/data.py")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(args.num_threads)
    selected_device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    device = torch.device(selected_device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but not available")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    config = {**FINAL_CONFIG, "embedding_path": str(embedding_path)}
    configs_path = output / "configs.json"
    configs = {CONFIG_ID: config}
    if configs_path.exists() and json.loads(configs_path.read_text()) != configs:
        raise ValueError("Existing final configuration differs; use a new output directory")
    write_json(configs_path, configs)
    source = {"expected_family": "Stanford GloVe 6B 300d",
              "input_path": str(embedding_path), "input_sha256": source_sha256(embedding_path),
              "official_reference": "https://nlp.stanford.edu/projects/glove/",
              "official_archive_url": "https://downloads.cs.stanford.edu/nlp/data/glove.6B.zip",
              "input_policy": "User-provided complete text file or train-only subset retaining original vector values; loader records actual coverage and input hash",
              "vocabulary_policy": "Train-only task vocabulary, min_freq=2, max_vocab=20000; pretrained vectors do not expand it"}
    protocol = {"study": "Standalone reproduction of the user-confirmed final model",
                "created_at_utc": datetime.now(timezone.utc).isoformat(), "seeds": seeds,
                "configuration": config, "configuration_selection": "Confirmed by user; no historical experiment artifacts required",
                "primary_endpoint": "final_epoch", "secondary_endpoint": "validation_bce_early_stop",
                "fixed_training": {"epochs": 15, "optimizer_updates": 1635, "batch_size": 64,
                                   "encoder_classifier_peak_lr": .001, "recurrent_dropout": 0.0},
                "scheduler": {"warmup_steps": 50, "planned_total_steps": 1635,
                              "minimum_embedding_lr": .000003, "minimum_encoder_classifier_lr": .00001,
                              "convention": "1-based updates; first factor1/50; step50 peak; step1635 floor; apply LR before optimizer.step"},
                "early_stop_rule": RULE,
                "test_policy": "Train every seed fully, write validation-only stopping decisions, then evaluate final/best and every epoch on test; never select a seed or checkpoint using test",
                "pretrained_source": source,
                "data_sha256": {split: hash_file(Path(DATA_DIR) / f"{split}.csv") for split in ("train", "validation", "test")},
                "entrypoint_sha256": hash_file(Path(__file__)),
                "metric_units": "Accuracies are fractions; losses are mean BCE; std is sample SD across requested training seeds, not a confidence interval",
                "limitations": "All15epochs execute; early stopping is a replay supplement. This is a reproduction on the previously used test set."}
    protocol_path = output / "protocol.json"
    if protocol_path.exists():
        old = json.loads(protocol_path.read_text())
        for key in ("seeds", "configuration", "fixed_training", "scheduler", "pretrained_source", "data_sha256", "entrypoint_sha256"):
            if old[key] != protocol[key]:
                raise ValueError(f"Existing final reproduction differs in {key}; use a new output directory")
    else:
        write_json(protocol_path, protocol)
    write_json(output / "source_provenance.json", source)
    command = [sys.executable, str(ROOT / "src/train_neural.py"), "--config-file", str(configs_path),
               "--seeds", *map(str, seeds), "--epochs", "15", "--no-early-stopping",
               "--device", str(device), "--num-threads", str(args.num_threads), "--output-dir", str(output)]
    subprocess.run(command + ["--defer-test"], cwd=ROOT, check=True)
    selection = validation_decisions(output, seeds)
    write_json(output / "selection.json", selection)
    subprocess.run(command + ["--evaluate-only"], cwd=ROOT, check=True)
    test = pd.read_csv(Path(DATA_DIR) / "test.csv", keep_default_na=False)
    validate_frame(test, "test")
    epoch_metrics = {seed: evaluate_epoch_checkpoints(
        output / "runs" / f"{CONFIG_ID}_seed{seed}", test, device) for seed in seeds}
    summarize_final(output, selection, epoch_metrics)
    print(f"Final reproduction complete: {output}; primary=epoch15, all{len(seeds)}seeds reported", flush=True)


if __name__ == "__main__":
    main()
