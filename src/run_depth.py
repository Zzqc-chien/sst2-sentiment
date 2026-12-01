"""Factorial LSTM/classifier depth experiment at hidden size 128.

Train complete trajectories on the allocated GPU, freeze validation decisions,
then evaluate all saved epochs. The original shallow baseline is rerun and
checked against the previous study before any new test evaluation.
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


DEPTHS = {"lstm1_fc1": (1, 1), "lstm2_fc1": (2, 1),
          "lstm1_fc2": (1, 2), "lstm2_fc2": (2, 2)}
RULE = {"monitor": "val_loss", "patience": 3, "min_delta": 0.0, "restore_best": True}
FIXED = {"kind": "lstm", "hidden_size": 128, "dropout": .5,
         "embedding_dim": 300, "embedding_source": "glove",
         "trainable_embeddings": True, "pooling": "last", "regularization": "none",
         "reg_lambda": 0.0, "embedding_learning_rate": .0003, "save_every_epoch": True}


def read_history(directory):
    with (Path(directory) / "history.csv").open(newline="") as handle:
        return [{key: int(value) if key == "epoch" else float(value)
                 for key, value in row.items()} for row in csv.DictReader(handle)]


def validation_decisions(output, seeds, patience=3):
    """Choose stopping epochs and architectures without opening test artifacts."""
    if patience != 3:
        raise ValueError("Keep patience=3 to match the previous stopping rule")
    per_run, ranking = [], []
    for config_id, (num_layers, fc_layers) in DEPTHS.items():
        decisions, parameters, totals = [], set(), set()
        for seed in seeds:
            directory = Path(output) / "runs" / f"{config_id}_seed{seed}"
            config = json.loads((directory / "config.json").read_text())
            metrics = json.loads((directory / "training_metrics.json").read_text())
            if (metrics.get("training_complete") is not True or metrics.get("epochs_trained") != 15
                    or metrics.get("optimizer_steps") != 1635 or metrics.get("save_every_epoch") is not True):
                raise ValueError(f"Incomplete checkpoint trajectory: {directory}")
            if (config.get("config_id") != config_id or metrics.get("config_id") != config_id
                    or config.get("seed") != seed or metrics.get("seed") != seed
                    or config.get("num_layers") != num_layers or config.get("fc_layers") != fc_layers):
                raise ValueError(f"Mismatched run identity or layer count: {directory}")
            required_settings = {**FIXED, "learning_rate": .001, "max_epochs": 15,
                                 "early_stopping": False, "primary_endpoint": "final_epoch"}
            if any(config.get(field) != value for field, value in required_settings.items()):
                raise ValueError(f"Unexpected fixed settings: {directory}")
            if any(not (directory / f"checkpoint_epoch_{epoch:02d}.pt").is_file() for epoch in range(1, 16)):
                raise ValueError(f"Missing epoch checkpoint: {directory}")
            history = read_history(directory)
            if len(history) != 15 or [row["epoch"] for row in history] != list(range(1, 16)):
                raise ValueError(f"Expected all 15 ordered history rows: {directory}")
            decision = {"config_id": config_id, "seed": seed, "num_layers": num_layers,
                        "fc_layers": fc_layers, "run_path": str(directory.resolve()),
                        "embedding_learning_rate": config["embedding_learning_rate"],
                        **replay_early_stopping(history, patience)}
            decisions.append(decision)
            per_run.append(decision)
            parameters.add(metrics["non_embedding_params"])
            totals.add(metrics["total_params"])
        if len(parameters) != 1 or len(totals) != 1:
            raise ValueError(f"Parameter counts differ within configuration {config_id}")
        ranking.append({"config_id": config_id, "num_layers": num_layers, "fc_layers": fc_layers,
                        "n_runs": len(seeds), "non_embedding_params": parameters.pop(),
                        "total_params": totals.pop(),
                        "selected_val_accuracy_mean": statistics.mean(row["best_val_accuracy"] for row in decisions),
                        "selected_val_loss_mean": statistics.mean(row["best_val_loss"] for row in decisions)})
    ranking.sort(key=lambda row: (-round(row["selected_val_accuracy_mean"], 12),
                                 row["selected_val_loss_mean"], row["non_embedding_params"], row["config_id"]))
    return {"rule": RULE, "test_used": False, "seeds": list(seeds), "per_run": per_run,
            "ranking": ranking, "selected_config_id": ranking[0]["config_id"],
            "architecture_selection": "higher mean BCE-selected validation accuracy, lower selected BCE, fewer non-embedding parameters, config id"}


def compare_previous_baseline(output, previous, seeds):
    """Confirm the backward-compatible shallow model retains its old trajectory."""
    comparisons = []
    for seed in seeds:
        current = Path(output) / "runs" / f"lstm1_fc1_seed{seed}"
        prior = Path(previous) / "runs" / f"emb_lr_3e-4_seed{seed}"
        new_metrics = json.loads((current / "training_metrics.json").read_text())
        old_metrics = json.loads((prior / "training_metrics.json").read_text())
        init_fields = ("initial_embedding_sha256", "initial_encoder_sha256", "initial_classifier_sha256")
        matching_initial = all(new_metrics.get(field) and new_metrics[field] == old_metrics.get(field)
                               for field in init_fields)
        strip_timing = lambda rows: [{key: value for key, value in row.items() if key != "epoch_seconds"}
                                    for row in rows]
        matching_history = strip_timing(read_history(current)) == strip_timing(read_history(prior))
        new = torch.load(current / "checkpoint_final.pt", map_location="cpu", weights_only=False)["state_dict"]
        old = torch.load(prior / "checkpoint_final.pt", map_location="cpu", weights_only=False)["state_dict"]
        matching_weights = new.keys() == old.keys() and all(torch.equal(new[key], old[key]) for key in old)
        comparisons.append({"seed": seed, "previous_run_path": str(prior.resolve()),
                            "matching_initial_hashes": matching_initial,
                            "identical_non_timing_history": matching_history,
                            "identical_final_state_dict": matching_weights})
        if not all((matching_initial, matching_history, matching_weights)):
            raise RuntimeError(f"The rerun baseline differs from the previous trajectory: seed {seed}")
    return {"previous_control_dir": str(Path(previous).resolve()), "per_seed": comparisons,
            "all_exactly_reproduced": True,
            "note": "Core source hashes change to support depth; the default model trajectory is independently verified."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/depth_h128")
    parser.add_argument("--control-dir", type=Path, default=ROOT / "results/early_stop_embed_lr")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument("--allocation-qos", default="rtx-intern")
    parser.add_argument("--skip-summary", action="store_true",
                        help="Finish training/evaluation now and generate the report separately")
    args = parser.parse_args()
    seeds = list(dict.fromkeys(args.seeds))
    output, control = args.output_dir.resolve(), args.control_dir.resolve()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(args.num_threads)
    output.mkdir(parents=True, exist_ok=True)
    source = json.loads((control / "source_assets.json").read_text())["old300"]
    if (hash_file(Path(source["filtered_path"])) != source["filtered_sha256"]
            or hash_file(ROOT / "data/train.csv") != source["train_sha256"]):
        raise ValueError("Pretrained source or its train-data provenance changed")
    previous_hashes = {}
    for seed in seeds:
        directory = control / "runs" / f"emb_lr_3e-4_seed{seed}"
        config = json.loads((directory / "config.json").read_text())
        for field, value in {**FIXED, "config_id": "emb_lr_3e-4", "seed": seed,
                             "learning_rate": .001, "max_epochs": 15, "num_layers": 1}.items():
            if config.get(field) != value:
                raise ValueError(f"Unexpected previous baseline setting: {field}")
        if config.get("embedding_sha256") != source["filtered_sha256"] or config.get("fc_layers", 1) != 1:
            raise ValueError("Previous baseline has a different source or classifier")
        for split, digest in config["data_sha256"].items():
            if hash_file(ROOT / "data" / f"{split}.csv") != digest:
                raise ValueError(f"Previous baseline used different data: {split}")
        previous_hashes[str(seed)] = {name: hash_file(directory / name) for name in
                                    ("config.json", "training_metrics.json", "history.csv", "checkpoint_final.pt",
                                     "epoch_test_metrics.csv", "epoch_test_evaluation.json")}
    configs = {name: {**FIXED, "embedding_path": str(Path(source["filtered_path"]).resolve()),
                      "num_layers": layers, "fc_layers": fc}
               for name, (layers, fc) in DEPTHS.items()}
    configs_path = output / "configs.json"
    if configs_path.exists() and json.loads(configs_path.read_text()) != configs:
        raise ValueError("Existing depth configurations differ; use a new output directory")
    write_json(configs_path, configs)
    write_json(output / "source_assets.json", {"old300": source})
    protocol = {"study": "2x2 LSTM and classifier depth at hidden size 128",
                "created_at_utc": datetime.now(timezone.utc).isoformat(), "seeds": seeds,
                "configurations": configs, "depths": DEPTHS,
                "previous_control_dir": str(control), "previous_artifact_sha256": previous_hashes,
                "fixed": {**FIXED, "encoder_classifier_learning_rate": .001,
                          "max_epochs": 15, "batch_size": 64, "vocab_min_freq": 2,
                          "max_vocab": 20000, "max_length": 128, "bidirectional": False},
                "architecture": {"fc1": "Linear(128, 1)",
                                 "fc2": "Linear(128, 128) -> ReLU -> Linear(128, 1)",
                                 "dropout": "p=0.5 on the last valid hidden state before the classifier",
                                 "recurrent_dropout": 0.0, "extra_classifier_dropout": 0.0},
                "early_stop_rule": RULE, "primary_endpoint": "replayed validation-BCE early stopping",
                "comparison_endpoint": "epoch 15",
                "test_policy": "Write all validation stopping and architecture choices before test evaluation; test curves never choose epochs or architectures.",
                "execution": {"device": args.device, "num_threads": args.num_threads,
                              "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                              "slurm_step_id": os.environ.get("SLURM_STEP_ID"),
                              "qos": os.environ.get("SLURM_JOB_QOS") or args.allocation_qos,
                              "hostname": socket.gethostname()},
                "limitations": ["One hidden size and previously validation-selected embedding learning rate.",
                                "Three paired seeds on a repeatedly used development test set; exploratory analysis.",
                                "All 15 epochs execute; early stopping is replayed and does not save actual compute.",
                                "Same initial embeddings; shared encoder initializations match when LSTM depth matches; different shapes/added layers change other initial weights."]}
    protocol_path = output / "protocol.json"
    if protocol_path.exists():
        existing = json.loads(protocol_path.read_text())
        for field in ("seeds", "configurations", "previous_control_dir", "previous_artifact_sha256", "early_stop_rule"):
            if existing[field] != protocol[field]:
                raise ValueError(f"Existing protocol differs in {field}")
    else:
        write_json(protocol_path, protocol)
    shared_hashes = {path: hash_file(path) for path in (ROOT / "results").glob("preds_*.csv")}
    command = [sys.executable, str(ROOT / "src/train_neural.py"), "--config-file", str(configs_path),
               "--seeds", *map(str, seeds), "--epochs", "15", "--no-early-stopping",
               "--device", args.device, "--num-threads", str(args.num_threads), "--output-dir", str(output)]
    subprocess.run(command + ["--defer-test"], check=True)
    write_json(output / "baseline_reproduction.json", compare_previous_baseline(output, control, seeds))
    write_json(output / "selection.json", validation_decisions(output, seeds))
    subprocess.run(command + ["--evaluate-only"], check=True)
    test = pd.read_csv(ROOT / "data/test.csv", keep_default_na=False)
    set_seed(seeds[0])
    for config_id in DEPTHS:
        for seed in seeds:
            evaluate_epoch_checkpoints(output / "runs" / f"{config_id}_seed{seed}", test, torch.device(args.device))
    if not args.skip_summary:
        subprocess.run([sys.executable, str(ROOT / "src/summarize_depth.py"), "--output-dir", str(output),
                        "--seeds", *map(str, seeds)], check=True)
    if any(hash_file(path) != digest for path, digest in shared_hashes.items()):
        raise RuntimeError("Shared prediction files unexpectedly changed")
    for seed in seeds:
        directory = control / "runs" / f"emb_lr_3e-4_seed{seed}"
        if any(hash_file(directory / name) != digest for name, digest in previous_hashes[str(seed)].items()):
            raise RuntimeError("Previous baseline artifacts unexpectedly changed")
    print(f"Depth comparison complete: {output}; previous artifacts unchanged", flush=True)


if __name__ == "__main__":
    main()
