"""Save all epochs, compare embedding learning rates and replay validation early stopping.

Run inside the interactive GPU allocation: python src/run_early_stop.py --device cuda
Test evaluation starts only after all validation stopping/LR choices are recorded.
"""

import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import socket
import statistics
import subprocess
import sys

import pandas as pd
import torch

from train_neural import ROOT, hash_file, set_seed, write_json


LEARNING_RATES = {"emb_lr_1e-3": .001, "emb_lr_3e-4": .0003, "emb_lr_1e-4": .0001}


def validation_decisions(output, config_ids, seeds, patience=3):
    """Make epoch and learning-rate choices using training/validation artifacts only."""
    from epoch_evaluation import replay_early_stopping
    per_run, ranking = [], []
    for config_id in config_ids:
        decisions = []
        for seed in seeds:
            directory = output / "runs" / f"{config_id}_seed{seed}"
            metrics = json.loads((directory / "training_metrics.json").read_text())
            if (not metrics.get("training_complete") or metrics["epochs_trained"] != 15
                    or metrics["optimizer_steps"] != 1635 or metrics.get("save_every_epoch") is not True):
                raise ValueError(f"Incomplete checkpoint trajectory: {directory}")
            if metrics["config_id"] != config_id or metrics["seed"] != seed:
                raise ValueError(f"Mismatched run identity: {directory}")
            if any(not (directory / f"checkpoint_epoch_{epoch:02d}.pt").is_file() for epoch in range(1, 16)):
                raise ValueError(f"Missing epoch checkpoint: {directory}")
            with (directory / "history.csv").open(newline="") as handle:
                history = [{key: int(value) if key == "epoch" else float(value)
                            for key, value in row.items()} for row in csv.DictReader(handle)]
            if len(history) != 15:
                raise ValueError(f"Expected all 15 history rows: {directory}")
            decision = {"config_id": config_id, "seed": seed,
                        "embedding_learning_rate": metrics["embedding_learning_rate"],
                        **replay_early_stopping(history, patience=patience)}
            decisions.append(decision)
            per_run.append(decision)
        ranking.append({"config_id": config_id, "n_runs": len(decisions),
                        "selected_val_loss_mean": statistics.mean(row["best_val_loss"] for row in decisions),
                        "selected_val_accuracy_mean": statistics.mean(row["best_val_accuracy"] for row in decisions)})
    ranking.sort(key=lambda row: (-round(row["selected_val_accuracy_mean"], 12),
                                 row["selected_val_loss_mean"], row["config_id"]))
    return {"rule": {"monitor": "val_loss", "patience": patience, "min_delta": 0.0, "restore_best": True},
            "test_used": False, "seeds": seeds, "per_run": per_run, "ranking": ranking,
            "selected_config_id": ranking[0]["config_id"],
            "lr_selection": "higher mean accuracy at BCE-selected checkpoints, then lower mean selected BCE, then config id"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/early_stop_embed_lr")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument("--allocation-qos", default="rtx-intern")
    args = parser.parse_args()
    args.seeds = list(dict.fromkeys(args.seeds))
    if args.patience < 1:
        parser.error("patience must be positive")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(args.num_threads)
    assets = json.loads((ROOT / "data/pretrained/source_assets.json").read_text())
    asset = assets["old300"]
    if hash_file(Path(asset["filtered_path"])) != asset["filtered_sha256"]:
        raise ValueError("GloVe 6B 300d task-vocabulary source changed")
    if asset["train_sha256"] != hash_file(ROOT / "data/train.csv"):
        raise ValueError("Pretrained subset was generated from different training data")
    configs = {name: {"kind": "lstm", "hidden_size": 128, "dropout": .5,
                      "embedding_dim": 300, "embedding_source": "glove",
                      "embedding_path": str(Path(asset["filtered_path"]).resolve()),
                      "trainable_embeddings": True, "pooling": "last", "regularization": "none",
                      "reg_lambda": 0.0, "embedding_learning_rate": rate, "save_every_epoch": True}
               for name, rate in LEARNING_RATES.items()}
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    configs_path = output / "configs.json"
    if configs_path.exists() and json.loads(configs_path.read_text()) != configs:
        raise ValueError("Existing LR study configurations differ; use a fresh output directory")
    write_json(configs_path, configs)
    write_json(output / "source_assets.json", {"old300": asset})
    protocol = {
        "study": "GloVe 6B 300d embedding learning rate and validation-BCE early stopping",
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "seeds": args.seeds,
        "configurations": configs,
        "fixed": {"kind": "lstm", "hidden_size": 128, "dropout": .5, "pooling": "last",
                  "embedding_dim": 300, "trainable_embeddings": True, "encoder_classifier_learning_rate": .001,
                  "max_epochs": 15, "batch_size": 64, "vocab_min_freq": 2, "max_vocab": 20000,
                  "max_length": 128, "regularization": "none"},
        "early_stop_rule": {"monitor": "val_loss", "patience": args.patience,
                            "min_delta": 0.0, "restore_best": True, "ties": "earliest epoch"},
        "training_execution": "Train all 15 epochs and save each checkpoint; replay the fixed stopping policy on the validation prefix. No actual stopping-time or compute-saving claim.",
        "primary_endpoint": "replayed validation early stopping",
        "comparison_endpoint": "epoch 15",
        "lr_selection": "higher mean validation accuracy at BCE-selected checkpoints, then lower mean validation BCE, then config id",
        "test_policy": "Write all stopping and LR decisions before evaluating any checkpoint on test. Per-epoch test curves are descriptive and never select epochs or LR.",
        "execution": {"device": args.device, "num_threads": args.num_threads,
                      "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                      "slurm_step_id": os.environ.get("SLURM_STEP_ID"),
                      "qos": os.environ.get("SLURM_JOB_QOS") or args.allocation_qos,
                      "hostname": socket.gethostname()},
        "limitations": "Three seeds on a repeatedly used test set; exploratory model-development analysis. Full trajectories allow policy replay because there is no future-dependent LR schedule or training intervention."}
    protocol_path = output / "protocol.json"
    if protocol_path.exists():
        existing = json.loads(protocol_path.read_text())
        for key in ("seeds", "configurations", "fixed", "early_stop_rule"):
            if existing[key] != protocol[key]:
                raise ValueError(f"Existing study protocol differs in {key}")
    else:
        write_json(protocol_path, protocol)
    shared_hashes = {path: hash_file(path) for path in (ROOT / "results").glob("preds_*.csv")}
    command = [sys.executable, str(ROOT / "src/train_neural.py"), "--config-file", str(configs_path),
               "--seeds", *map(str, args.seeds), "--epochs", "15", "--no-early-stopping",
               "--device", args.device, "--num-threads", str(args.num_threads), "--output-dir", str(output)]
    subprocess.run(command + ["--defer-test"], check=True)
    write_json(output / "selection.json", validation_decisions(output, list(configs), args.seeds, args.patience))
    subprocess.run(command + ["--evaluate-only"], check=True)
    from epoch_evaluation import evaluate_epoch_checkpoints
    test = pd.read_csv(ROOT / "data/test.csv", keep_default_na=False)
    set_seed(args.seeds[0])
    for config_id in configs:
        for seed in args.seeds:
            evaluate_epoch_checkpoints(output / "runs" / f"{config_id}_seed{seed}", test, torch.device(args.device))
    subprocess.run([sys.executable, str(ROOT / "src/summarize_early_stop.py"), "--output-dir", str(output),
                    "--seeds", *map(str, args.seeds)], check=True)
    if any(hash_file(path) != digest for path, digest in shared_hashes.items()):
        raise RuntimeError("Shared predictions unexpectedly changed")
    print(f"Early-stop/LR study complete: {output}; shared predictions unchanged", flush=True)


if __name__ == "__main__":
    main()
