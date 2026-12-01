"""Compare fixed learning rates with a step-wise warmup/cosine schedule."""

import argparse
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
from run_depth import read_history
from train_neural import ROOT, hash_file, set_seed, write_json


SCHEMES = {"fixed_lr": "none", "warmup_cosine": "warmup_cosine"}
RULE = {"monitor": "val_loss", "patience": 3, "min_delta": 0.0, "restore_best": True}
FIXED = {"kind": "lstm", "hidden_size": 128, "num_layers": 1, "fc_layers": 1,
         "embedding_dim": 300, "dropout": .5, "pooling": "last",
         "embedding_source": "glove", "trainable_embeddings": True,
         "embedding_learning_rate": .0003, "regularization": "none", "reg_lambda": 0.0,
         "save_every_epoch": True}
SCHEDULE = {"warmup_ratio": .03, "min_lr_ratio": .01}


def architecture_settings(num_layers=1, fc_layers=1):
    if (type(num_layers) is not int or num_layers not in {1, 2}
            or type(fc_layers) is not int or fc_layers not in {1, 2}):
        raise ValueError("Scheduler comparisons require 1 or 2 LSTM and FC layers")
    return {**FIXED, "num_layers": num_layers, "fc_layers": fc_layers}


def validation_decisions(output, seeds, num_layers=1, fc_layers=1):
    """Freeze stopping and schedule choices using validation artifacts only."""
    fixed = architecture_settings(num_layers, fc_layers)
    per_run, ranking = [], []
    for config_id, scheduler in SCHEMES.items():
        decisions = []
        for seed in seeds:
            directory = Path(output) / "runs" / f"{config_id}_seed{seed}"
            config = json.loads((directory / "config.json").read_text())
            metrics = json.loads((directory / "training_metrics.json").read_text())
            required = {**fixed, **SCHEDULE, "lr_scheduler": scheduler, "learning_rate": .001,
                        "max_epochs": 15, "early_stopping": False, "primary_endpoint": "final_epoch"}
            if (config.get("config_id") != config_id or metrics.get("config_id") != config_id
                    or config.get("seed") != seed or metrics.get("seed") != seed):
                raise ValueError(f"Mismatched run identity: {directory}")
            if any(config.get(field) != value for field, value in required.items()):
                raise ValueError(f"Unexpected fixed or scheduler settings: {directory}")
            if (metrics.get("training_complete") is not True or metrics.get("epochs_trained") != 15
                    or metrics.get("optimizer_steps") != 1635 or metrics.get("save_every_epoch") is not True):
                raise ValueError(f"Incomplete checkpoint trajectory: {directory}")
            if any(not (directory / f"checkpoint_epoch_{epoch:02d}.pt").is_file() for epoch in range(1, 16)):
                raise ValueError(f"Missing epoch checkpoint: {directory}")
            history = read_history(directory)
            if len(history) != 15 or [row["epoch"] for row in history] != list(range(1, 16)):
                raise ValueError(f"Expected all 15 ordered history rows: {directory}")
            decision = {"config_id": config_id, "seed": seed, "run_path": str(directory.resolve()),
                        "num_layers": num_layers, "fc_layers": fc_layers,
                        "lr_scheduler": scheduler, **SCHEDULE,
                        "embedding_learning_rate": config["embedding_learning_rate"],
                        **replay_early_stopping(history, 3)}
            decisions.append(decision)
            per_run.append(decision)
        ranking.append({"config_id": config_id, "n_runs": len(seeds),
                        "selected_val_accuracy_mean": statistics.mean(row["best_val_accuracy"] for row in decisions),
                        "selected_val_loss_mean": statistics.mean(row["best_val_loss"] for row in decisions)})
    ranking.sort(key=lambda row: (-round(row["selected_val_accuracy_mean"], 12),
                                 row["selected_val_loss_mean"], row["config_id"]))
    return {"rule": RULE, "test_used": False, "seeds": list(seeds), "per_run": per_run,
            "ranking": ranking, "selected_config_id": ranking[0]["config_id"],
            "schedule_selection": "higher mean BCE-selected validation accuracy, lower selected BCE, config id"}


def compare_previous_baseline(output, previous, seeds, num_layers=1, fc_layers=1):
    architecture_settings(num_layers, fc_layers)
    prior_id = f"lstm{num_layers}_fc{fc_layers}"
    comparisons = []
    for seed in seeds:
        current = Path(output) / "runs" / f"fixed_lr_seed{seed}"
        prior = Path(previous) / "runs" / f"{prior_id}_seed{seed}"
        new_metrics = json.loads((current / "training_metrics.json").read_text())
        old_metrics = json.loads((prior / "training_metrics.json").read_text())
        fields = ("initial_embedding_sha256", "initial_encoder_sha256", "initial_classifier_sha256")
        matching_initial = all(new_metrics.get(key) and new_metrics[key] == old_metrics.get(key) for key in fields)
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
            raise RuntimeError(f"The fixed-LR baseline differs from the previous trajectory: seed {seed}")
    return {"all_exactly_reproduced": True, "previous_control_dir": str(Path(previous).resolve()),
            "per_seed": comparisons}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--control-dir", type=Path, default=ROOT / "results/depth_h128")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--num-layers", type=int, choices=(1, 2), default=1)
    parser.add_argument("--fc-layers", type=int, choices=(1, 2), default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument("--allocation-qos", default="rtx-intern")
    parser.add_argument("--skip-summary", action="store_true")
    args = parser.parse_args()
    seeds = list(dict.fromkeys(args.seeds))
    fixed = architecture_settings(args.num_layers, args.fc_layers)
    prior_id = f"lstm{args.num_layers}_fc{args.fc_layers}"
    if args.output_dir is None:
        suffix = "" if (args.num_layers, args.fc_layers) == (1, 1) else f"_{prior_id}"
        args.output_dir = ROOT / f"results/warmup_cosine{suffix}"
    output, control = args.output_dir.resolve(), args.control_dir.resolve()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(args.num_threads)
    output.mkdir(parents=True, exist_ok=True)
    source = json.loads((control / "source_assets.json").read_text())["old300"]
    if (hash_file(Path(source["filtered_path"])) != source["filtered_sha256"]
            or hash_file(ROOT / "data/train.csv") != source["train_sha256"]):
        raise ValueError("Pretrained source or its train-data provenance changed")
    prior_hashes = {}
    for seed in seeds:
        directory = control / "runs" / f"{prior_id}_seed{seed}"
        config = json.loads((directory / "config.json").read_text())
        expected = {**fixed, "learning_rate": .001, "max_epochs": 15, "early_stopping": False,
                    "config_id": prior_id, "seed": seed}
        if any(config.get(key) != value for key, value in expected.items()):
            raise ValueError("Previous baseline used different architecture or fixed settings")
        if config.get("embedding_sha256") != source["filtered_sha256"] or config.get("lr_scheduler", "none") != "none":
            raise ValueError("Previous baseline has a different source or schedule")
        for split, digest in config["data_sha256"].items():
            if hash_file(ROOT / "data" / f"{split}.csv") != digest:
                raise ValueError(f"Previous baseline used different data: {split}")
        prior_hashes[str(seed)] = {name: hash_file(directory / name) for name in
                                 ("config.json", "training_metrics.json", "history.csv", "checkpoint_final.pt",
                                  "epoch_test_metrics.csv", "epoch_test_evaluation.json")}
    configs = {name: {**fixed, **SCHEDULE, "lr_scheduler": scheduler,
                      "embedding_path": str(Path(source["filtered_path"]).resolve())}
               for name, scheduler in SCHEMES.items()}
    configs_path = output / "configs.json"
    if configs_path.exists() and json.loads(configs_path.read_text()) != configs:
        raise ValueError("Existing scheduler settings differ; use a new output directory")
    write_json(configs_path, configs)
    write_json(output / "source_assets.json", {"old300": source})
    protocol = {"study": f"Fixed LR versus linear warmup plus cosine: hidden128, {args.num_layers} LSTM / {args.fc_layers} FC",
                "created_at_utc": datetime.now(timezone.utc).isoformat(), "seeds": seeds,
                "configurations": configs, "fixed": {**fixed, "encoder_classifier_learning_rate": .001,
                                                     "max_epochs": 15, "batch_size": 64},
                "scheduler": {**SCHEDULE, "planned_total_steps": 1635, "warmup_steps": 50,
                              "minimum_encoder_classifier_lr": .00001,
                              "minimum_embedding_lr": .000003,
                              "convention": "1-based optimizer updates; first factor 1/50, step 50 peak, step 1635 floor; LR applied before optimizer.step",
                              "horizon": "Fixed at the planned 15 epochs, including early-stopping replay"},
                "previous_control_dir": str(control), "previous_artifact_sha256": prior_hashes,
                "early_stop_rule": RULE, "primary_endpoint": "replayed validation-BCE early stopping",
                "comparison_endpoint": "epoch 15",
                "test_policy": "Freeze all validation stopping and schedule choices before test evaluation; test curves never choose the schedule or checkpoints.",
                "execution": {"device": args.device, "num_threads": args.num_threads,
                              "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                              "slurm_step_id": os.environ.get("SLURM_STEP_ID"),
                              "qos": os.environ.get("SLURM_JOB_QOS") or args.allocation_qos,
                              "hostname": socket.gethostname()},
                "limitations": ["Three paired seeds on a repeatedly used development test set; exploratory comparison.",
                                "All 15 epochs execute; early stopping is replayed without actual compute savings.",
                                "Warmup and cosine are changed together; their separate effects are not isolated.",
                                "One architecture, peak learning rate pair and user-specified schedule."]}
    protocol_path = output / "protocol.json"
    if protocol_path.exists():
        existing = json.loads(protocol_path.read_text())
        for key in ("seeds", "configurations", "scheduler", "previous_control_dir", "previous_artifact_sha256", "early_stop_rule"):
            if existing[key] != protocol[key]:
                raise ValueError(f"Existing protocol differs in {key}")
    else:
        write_json(protocol_path, protocol)
    shared_hashes = {path: hash_file(path) for path in (ROOT / "results").glob("preds_*.csv")}
    command = [sys.executable, str(ROOT / "src/train_neural.py"), "--config-file", str(configs_path),
               "--seeds", *map(str, seeds), "--epochs", "15", "--no-early-stopping",
               "--device", args.device, "--num-threads", str(args.num_threads), "--output-dir", str(output)]
    subprocess.run(command + ["--defer-test"], check=True)
    write_json(output / "baseline_reproduction.json", compare_previous_baseline(
        output, control, seeds, args.num_layers, args.fc_layers))
    write_json(output / "selection.json", validation_decisions(output, seeds, args.num_layers, args.fc_layers))
    subprocess.run(command + ["--evaluate-only"], check=True)
    test = pd.read_csv(ROOT / "data/test.csv", keep_default_na=False)
    set_seed(seeds[0])
    for name in SCHEMES:
        for seed in seeds:
            evaluate_epoch_checkpoints(output / "runs" / f"{name}_seed{seed}", test, torch.device(args.device))
    if not args.skip_summary:
        subprocess.run([sys.executable, str(ROOT / "src/summarize_scheduler.py"), "--output-dir", str(output),
                        "--seeds", *map(str, seeds), "--num-layers", str(args.num_layers),
                        "--fc-layers", str(args.fc_layers)], check=True)
    if any(hash_file(path) != digest for path, digest in shared_hashes.items()):
        raise RuntimeError("Shared prediction files unexpectedly changed")
    for seed in seeds:
        directory = control / "runs" / f"{prior_id}_seed{seed}"
        if any(hash_file(directory / name) != digest for name, digest in prior_hashes[str(seed)].items()):
            raise RuntimeError("Previous baseline artifacts unexpectedly changed")
    print(f"Scheduler comparison complete: {output}; previous artifacts unchanged", flush=True)


if __name__ == "__main__":
    main()
