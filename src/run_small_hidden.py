"""Compare hidden sizes 32/64 with the existing, matched hidden-128 study.

Run on an allocated GPU: python src/run_small_hidden.py --device cuda
The hidden-128 control is referenced in place, preserving its original identity.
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

from epoch_evaluation import evaluate_epoch_checkpoints, replay_early_stopping
from train_neural import ROOT, hash_file, set_seed, write_json


WIDTHS = {"hidden32": 32, "hidden64": 64, "hidden128": 128}


def run_paths(output, control_dir, seeds):
    return {(config_id, seed): (Path(control_dir) / "runs" / f"emb_lr_3e-4_seed{seed}"
                                if hidden == 128 else Path(output) / "runs" / f"{config_id}_seed{seed}")
            for config_id, hidden in WIDTHS.items() for seed in seeds}


def validation_decisions(output, control_dir, seeds, patience=3):
    per_run, ranking = [], []
    paths = run_paths(output, control_dir, seeds)
    for config_id, hidden in WIDTHS.items():
        decisions, parameters = [], set()
        total_parameters = set()
        for seed in seeds:
            directory = paths[config_id, seed]
            metrics = json.loads((directory / "training_metrics.json").read_text())
            config = json.loads((directory / "config.json").read_text())
            expected_id = "emb_lr_3e-4" if hidden == 128 else config_id
            if (metrics.get("training_complete") is not True or metrics.get("epochs_trained") != 15
                    or metrics.get("optimizer_steps") != 1635 or metrics.get("save_every_epoch") is not True):
                raise ValueError(f"Incomplete checkpoint trajectory: {directory}")
            if (metrics.get("config_id") != expected_id or metrics.get("seed") != seed
                    or config.get("config_id") != expected_id or config.get("seed") != seed
                    or config.get("hidden_size") != hidden):
                raise ValueError(f"Mismatched source run identity or width: {directory}")
            if any(not (directory / f"checkpoint_epoch_{epoch:02d}.pt").is_file() for epoch in range(1, 16)):
                raise ValueError(f"Missing epoch checkpoint: {directory}")
            with (directory / "history.csv").open(newline="") as handle:
                history = [{key: int(value) if key == "epoch" else float(value)
                            for key, value in row.items()} for row in csv.DictReader(handle)]
            if len(history) != 15:
                raise ValueError(f"Incomplete 15-epoch history: {directory}")
            decision = {"config_id": config_id, "source_config_id": expected_id, "seed": seed,
                        "hidden_size": hidden, "run_path": str(directory.resolve()),
                        "reused_control": hidden == 128,
                        "embedding_learning_rate": metrics["embedding_learning_rate"],
                        **replay_early_stopping(history, patience)}
            decisions.append(decision)
            per_run.append(decision)
            parameters.add(metrics["non_embedding_params"])
            total_parameters.add(metrics["total_params"])
        if len(parameters) != 1 or len(total_parameters) != 1:
            raise ValueError(f"Parameter counts differ within width {hidden}")
        ranking.append({"config_id": config_id, "hidden_size": hidden, "n_runs": len(seeds),
                        "selected_val_accuracy_mean": statistics.mean(row["best_val_accuracy"] for row in decisions),
                        "selected_val_loss_mean": statistics.mean(row["best_val_loss"] for row in decisions),
                        "non_embedding_params": parameters.pop(), "total_params": total_parameters.pop()})
    ranking.sort(key=lambda row: (-round(row["selected_val_accuracy_mean"], 12),
                                 row["selected_val_loss_mean"], row["non_embedding_params"], row["config_id"]))
    return {"rule": {"monitor": "val_loss", "patience": patience, "min_delta": 0.0, "restore_best": True},
            "test_used": False, "seeds": seeds, "per_run": per_run, "ranking": ranking,
            "selected_config_id": ranking[0]["config_id"],
            "width_selection": "higher mean BCE-selected validation accuracy, lower selected BCE, fewer non-embedding parameters, config id"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/small_hidden")
    parser.add_argument("--control-dir", type=Path, default=ROOT / "results/early_stop_embed_lr")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument("--allocation-qos", default="rtx-intern")
    args = parser.parse_args()
    seeds = list(dict.fromkeys(args.seeds))
    output, control = args.output_dir.resolve(), args.control_dir.resolve()
    if args.patience != 3:
        parser.error("Keep patience=3 to match the reused hidden-128 comparison")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(args.num_threads)
    output.mkdir(parents=True, exist_ok=True)
    source = json.loads((control / "source_assets.json").read_text())["old300"]
    if hash_file(Path(source["filtered_path"])) != source["filtered_sha256"]:
        raise ValueError("The pretrained source changed")
    control_hashes = {}
    first_config = None
    for seed in seeds:
        directory = control / "runs" / f"emb_lr_3e-4_seed{seed}"
        config = json.loads((directory / "config.json").read_text())
        if first_config is None:
            first_config = config
        for name, digest in config["code_sha256"].items():
            if hash_file(ROOT / "src" / name) != digest:
                raise ValueError(f"Code differs from the reused control: {name}")
        for split, digest in config["data_sha256"].items():
            if hash_file(ROOT / "data" / f"{split}.csv") != digest:
                raise ValueError(f"Data differs from the reused control: {split}")
        control_hashes[str(seed)] = {name: hash_file(directory / name) for name in
                                    ("config.json", "training_metrics.json", "history.csv",
                                     "epoch_test_metrics.csv", "epoch_test_evaluation.json")}
    configs = {config_id: {"kind": "lstm", "hidden_size": hidden, "dropout": .5,
                          "embedding_dim": 300, "embedding_source": "glove",
                          "embedding_path": str(Path(source["filtered_path"]).resolve()),
                          "trainable_embeddings": True, "pooling": "last", "regularization": "none",
                          "reg_lambda": 0.0, "embedding_learning_rate": .0003, "save_every_epoch": True}
               for config_id, hidden in WIDTHS.items() if hidden != 128}
    for field, expected in (("hidden_size", 128), ("embedding_learning_rate", .0003), ("learning_rate", .001),
                            ("dropout", .5), ("pooling", "last"), ("max_epochs", 15), ("save_every_epoch", True)):
        if first_config.get(field) != expected:
            raise ValueError(f"Unexpected control setting: {field}")
    configs_path = output / "configs.json"
    if configs_path.exists() and json.loads(configs_path.read_text()) != configs:
        raise ValueError("Existing width study configurations differ; use a new output directory")
    write_json(configs_path, configs)
    write_json(output / "source_assets.json", {"old300": source})
    protocol = {"study": "Smaller LSTM hidden widths, conditional on embedding LR=3e-4",
                "created_at_utc": datetime.now(timezone.utc).isoformat(), "seeds": seeds,
                "configurations": configs, "comparison_widths": WIDTHS,
                "control_dir": str(control), "control_artifact_sha256": control_hashes,
                "fixed": {"embedding_dim": 300, "embedding_learning_rate": .0003,
                          "encoder_classifier_learning_rate": .001, "dropout": .5, "pooling": "last",
                          "trainable_embeddings": True, "max_epochs": 15, "batch_size": 64,
                          "vocab_min_freq": 2, "max_length": 128, "regularization": "none"},
                "early_stop_rule": {"monitor": "val_loss", "patience": 3, "min_delta": 0.0, "restore_best": True},
                "primary_endpoint": "replayed validation-BCE early stopping", "comparison_endpoint": "epoch 15",
                "test_policy": "New width stopping and selection decisions are recorded before their test evaluation. Reused controls are referenced without retraining or modifying their files.",
                "execution": {"device": args.device, "num_threads": args.num_threads,
                              "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                              "slurm_step_id": os.environ.get("SLURM_STEP_ID"),
                              "qos": os.environ.get("SLURM_JOB_QOS") or args.allocation_qos,
                              "hostname": socket.gethostname()},
                "limitations": ["Conditional width study at one previously validation-selected LR, not a joint width/LR search.",
                                "Three seeds; reused development test set; exploratory results.",
                                "All 15 epochs are executed; stopping is replayed from validation history.",
                                "Embedding parameters stay fixed in count, so total and encoder/classifier savings differ."]}
    protocol_path = output / "protocol.json"
    if protocol_path.exists():
        existing = json.loads(protocol_path.read_text())
        for field in ("seeds", "configurations", "control_dir", "control_artifact_sha256", "early_stop_rule"):
            if existing[field] != protocol[field]:
                raise ValueError(f"Existing protocol differs in {field}")
    else:
        write_json(protocol_path, protocol)
    shared_hashes = {path: hash_file(path) for path in (ROOT / "results").glob("preds_*.csv")}
    command = [sys.executable, str(ROOT / "src/train_neural.py"), "--config-file", str(configs_path),
               "--seeds", *map(str, seeds), "--epochs", "15", "--no-early-stopping",
               "--device", args.device, "--num-threads", str(args.num_threads), "--output-dir", str(output)]
    subprocess.run(command + ["--defer-test"], check=True)
    write_json(output / "selection.json", validation_decisions(output, control, seeds))
    subprocess.run(command + ["--evaluate-only"], check=True)
    test = pd.read_csv(ROOT / "data/test.csv", keep_default_na=False)
    set_seed(seeds[0])
    for config_id, hidden in WIDTHS.items():
        if hidden == 128:
            continue
        for seed in seeds:
            evaluate_epoch_checkpoints(output / "runs" / f"{config_id}_seed{seed}", test, torch.device(args.device))
    subprocess.run([sys.executable, str(ROOT / "src/summarize_small_hidden.py"), "--output-dir", str(output),
                    "--control-dir", str(control), "--seeds", *map(str, seeds)], check=True)
    if any(hash_file(path) != digest for path, digest in shared_hashes.items()):
        raise RuntimeError("Shared predictions unexpectedly changed")
    for seed in seeds:
        directory = control / "runs" / f"emb_lr_3e-4_seed{seed}"
        if any(hash_file(directory / name) != digest for name, digest in control_hashes[str(seed)].items()):
            raise RuntimeError("Reused hidden-128 control artifacts unexpectedly changed")
    print(f"Small-hidden comparison complete: {output}; shared predictions unchanged", flush=True)


if __name__ == "__main__":
    main()
