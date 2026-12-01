"""Compare GloVe sources and modest LSTM widths on three paired training seeds.

Run inside a GPU allocation: python src/run_scaling.py --device cuda
All five conditions are specified before any test evaluation.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import socket
import statistics
import subprocess
import sys

from train_neural import ROOT, hash_file, write_json


CONFIG_SPECS = {
    "old100_h128": ("old100", 100, 128),
    "old300_h128": ("old300", 300, 128),
    "dolma300_h128": ("dolma300", 300, 128),
    "dolma300_h256": ("dolma300", 300, 256),
    "dolma300_h512": ("dolma300", 300, 512),
}


def source_sha256(path):
    """Hash multi-gigabyte vector sources without loading them all into RAM."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def select_by_validation(output, config_ids, seeds):
    """Read training-only metrics, never test predictions or test metrics."""
    ranking = []
    for config_id in config_ids:
        records = []
        for seed in seeds:
            path = output / "runs" / f"{config_id}_seed{seed}" / "training_metrics.json"
            run = json.loads(path.read_text())
            if not run.get("training_complete") or run["epochs_trained"] != 15 or run["optimizer_steps"] != 1635:
                raise ValueError(f"Incomplete 15-epoch budget: {path}")
            if run["config_id"] != config_id or run["seed"] != seed or run["primary_endpoint"] != "final_epoch":
                raise ValueError(f"Mismatched training identity or endpoint: {path}")
            records.append(run)
        parameters = {run["non_embedding_params"] for run in records}
        total_parameters = {run["total_params"] for run in records}
        if len(parameters) != 1 or len(total_parameters) != 1:
            raise ValueError(f"Parameter counts differ within {config_id}")
        ranking.append({"config_id": config_id, "n_runs": len(records),
                        "final_val_accuracy_mean": statistics.mean(run["final_val_accuracy"] for run in records),
                        "final_val_loss_mean": statistics.mean(run["final_val_loss"] for run in records),
                        "non_embedding_params": parameters.pop(), "total_params": total_parameters.pop()})
    ranking.sort(key=lambda row: (-round(row["final_val_accuracy_mean"], 12),
                                 row["final_val_loss_mean"], row["non_embedding_params"], row["config_id"]))
    return {"primary_endpoint": "final_epoch", "test_used": False, "seeds": seeds,
            "selected_config_id": ranking[0]["config_id"], "ranking": ranking,
            "tie_breakers": ["mean final validation accuracy descending (rounded to 12 decimal places)",
                             "mean final validation BCE ascending", "non-embedding parameters ascending", "config id"]}


def make_configs(assets):
    configs = {}
    for config_id, (asset_id, dimension, hidden) in CONFIG_SPECS.items():
        asset = assets[asset_id]
        if asset["dimension"] != dimension:
            raise ValueError(f"Wrong pretrained dimension for {asset_id}")
        configs[config_id] = {
            "kind": "lstm", "hidden_size": hidden, "dropout": .5,
            "regularization": "none", "reg_lambda": 0.0, "pooling": "last",
            "embedding_dim": dimension, "embedding_source": "glove",
            "embedding_path": str(Path(asset["filtered_path"]).resolve()),
            "trainable_embeddings": True,
        }
    return configs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-assets", type=Path, default=ROOT / "data/pretrained/source_assets.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/dolma_scaling")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument("--allocation-qos", default=None)
    args = parser.parse_args()
    args.seeds = list(dict.fromkeys(args.seeds))
    assets = json.loads(args.source_assets.read_text())
    train_hash = hash_file(ROOT / "data/train.csv")
    for asset_id in ("old100", "old300", "dolma300"):
        asset = assets[asset_id]
        if hash_file(Path(asset["filtered_path"])) != asset["filtered_sha256"]:
            raise ValueError(f"Filtered source changed: {asset_id}")
        if asset["train_sha256"] != train_hash:
            raise ValueError(f"Asset was filtered using different training data: {asset_id}")
        if source_sha256(asset["source_file"]) != asset["source_sha256"]:
            raise ValueError(f"Original pretrained source changed: {asset_id}")
    if len({asset["vocab_sha256"] for asset in assets.values()}) != 1:
        raise ValueError("Filtered source vocabularies differ")
    configs = make_configs(assets)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    configs_path = output / "configs.json"
    if configs_path.exists() and json.loads(configs_path.read_text()) != configs:
        raise ValueError("Existing scaling configurations differ; use a new output directory")
    write_json(configs_path, configs)
    write_json(output / "source_assets.json", assets)
    protocol = {
        "study": "GloVe dimensionality, updated pretraining source, and LSTM width",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seeds": args.seeds, "configurations": configs,
        "config_source_asset": {name: spec[0] for name, spec in CONFIG_SPECS.items()},
        "fixed": {"dropout": .5, "trainable_embeddings": True, "pooling": "last", "epochs": 15,
                  "learning_rate": .001, "batch_size": 64, "regularization": "none",
                  "vocab_min_freq": 2, "max_vocab": 20000, "max_length": 128,
                  "num_layers": 1, "bidirectional": False},
        "primary_endpoint": "final_epoch", "secondary_endpoint": "best_validation_checkpoint",
        "selection": "mean final validation accuracy, then mean validation BCE, fewer non-embedding parameters, config id",
        "test_policy": "Select from all completed training-only metrics before parsing test data. Evaluate all declared configurations afterward; do not select from test.",
        "filtered_vectors": "Raw source lines selected using training-only vocabulary, preserving original values. Source and subset hashes are recorded separately.",
        "execution": {"device": args.device, "num_threads": args.num_threads,
                      "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                      "slurm_step_id": os.environ.get("SLURM_STEP_ID"),
                      "slurm_job_qos": os.environ.get("SLURM_JOB_QOS") or args.allocation_qos,
                      "hostname": socket.gethostname(),
                      "slurm_node_list": os.environ.get("SLURM_JOB_NODELIST")},
        "limitations": ["Three training seeds; reused test set; exploratory results.",
                        "Equal epochs and updates control data exposure, not FLOPs or elapsed time.",
                        "Pretraining-source comparison includes corpus, vocabulary, and source training changes.",
                        "The task vocabulary is unchanged; larger source vocabulary does not automatically eliminate UNK."]}
    protocol_path = output / "protocol.json"
    if protocol_path.exists():
        previous = json.loads(protocol_path.read_text())
        for field in ("seeds", "configurations", "fixed", "primary_endpoint"):
            if previous[field] != protocol[field]:
                raise ValueError(f"Existing protocol differs in {field}")
    else:
        write_json(protocol_path, protocol)
    shared_hashes = {path: hash_file(path) for path in (ROOT / "results").glob("preds_*.csv")}
    command = [sys.executable, str(ROOT / "src/train_neural.py"), "--config-file", str(configs_path),
               "--seeds", *map(str, args.seeds), "--epochs", "15", "--no-early-stopping",
               "--device", args.device, "--num-threads", str(args.num_threads), "--output-dir", str(output)]
    subprocess.run(command + ["--defer-test"], check=True)
    write_json(output / "selection.json", select_by_validation(output, list(configs), args.seeds))
    subprocess.run(command + ["--evaluate-only"], check=True)
    subprocess.run([sys.executable, str(ROOT / "src/summarize_scaling.py"), "--output-dir", str(output),
                    "--seeds", *map(str, args.seeds)], check=True)
    if any(hash_file(path) != digest for path, digest in shared_hashes.items()):
        raise RuntimeError("Shared prediction outputs unexpectedly changed")
    print(f"Scaling study complete: {output}; shared predictions unchanged", flush=True)


if __name__ == "__main__":
    main()
