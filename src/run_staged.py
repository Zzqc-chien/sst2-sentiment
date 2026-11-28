"""Run the fixed-15-epoch validation-led dropout, width, and L1/L2 study."""

import argparse
import csv
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SEEDS = [42, 43, 44]
CONFIRMATION_SEEDS = [45, 46]
WIDTHS = [32, 64, 128, 256, 512]
LAMBDAS = [1e-6, 1e-5, 1e-4, 1e-3]
EPOCHS = 15
SELECTION_RULE = ("mean final_val_accuracy descending; mean final_val_loss ascending; "
                  "fewer non_embedding_params; config_id")


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def dropout_suffix(value):
    return format(value, "g").replace(".", "")


def base_config(kind, hidden_size, dropout):
    return {"kind": kind, "hidden_size": hidden_size, "dropout": dropout,
            "regularization": "none", "reg_lambda": 0.0}


def initial_configs():
    return {
        "rnn_h128_d0": base_config("rnn", 128, 0.0),
        "lstm_h128_d0": base_config("lstm", 128, 0.0),
        "rnn_h304_d0": base_config("rnn", 304, 0.0),
        "lstm_h128_d02": base_config("lstm", 128, 0.2),
        "lstm_h128_d05": base_config("lstm", 128, 0.5),
    }


def validation_selection(output, config_ids, seeds=SEEDS):
    """Read only training metrics; test files are not consulted for selection."""
    candidates = []
    for config_id in config_ids:
        rows = []
        for seed in seeds:
            path = output / "runs" / f"{config_id}_seed{seed}" / "training_metrics.json"
            row = json.loads(path.read_text())
            if row["epochs_trained"] != EPOCHS:
                raise ValueError(f"{path}: expected exactly {EPOCHS} completed epochs")
            rows.append(row)
        counts = {row["non_embedding_params"] for row in rows}
        if len(counts) != 1:
            raise ValueError(f"Inconsistent parameter counts for {config_id}")
        candidates.append({
            "config_id": config_id,
            "mean_final_val_accuracy": statistics.mean(row["final_val_accuracy"] for row in rows),
            "std_final_val_accuracy": statistics.stdev(row["final_val_accuracy"] for row in rows),
            "mean_final_val_loss": statistics.mean(row["final_val_loss"] for row in rows),
            "non_embedding_params": counts.pop(),
            "seeds": list(seeds),
        })
    # Accuracies are fractions with a common integer denominator. Round only to
    # remove binary floating-point noise when different seeds have equal totals.
    ranked = sorted(candidates, key=lambda row: (
        -round(row["mean_final_val_accuracy"], 12), row["mean_final_val_loss"],
        row["non_embedding_params"], row["config_id"]))
    return {"selected_config_id": ranked[0]["config_id"],
            "selection_rule": SELECTION_RULE, "validation_candidates": ranked,
            "test_used": False, "selected_at_utc": timestamp()}


def run_python(script, arguments):
    command = [sys.executable, str(ROOT / "src" / script), *map(str, arguments)]
    print("RUN", " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def train(output, config_ids, seeds, device, threads, evaluate=False):
    arguments = ["--config-file", output / "configs.json", "--configs", *config_ids,
                 "--seeds", *seeds, "--epochs", EPOCHS, "--no-early-stopping",
                 "--device", device, "--num-threads", threads,
                 "--output-dir", output,
                 "--evaluate-only" if evaluate else "--defer-test"]
    run_python("train_neural.py", arguments)


def publish_predictions(output):
    """Update the shared interface only after the full final report succeeds."""
    source = output / "canonical_preds"
    with (ROOT / "data" / "test.csv").open(newline="") as stream:
        test = list(csv.DictReader(stream))
    for name in ("rnn", "lstm"):
        path = source / f"preds_{name}.csv"
        with path.open(newline="") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != ["text", "label", "pred"]:
                raise ValueError(f"Unexpected shared prediction interface: {path}")
            rows = list(reader)
        if len(rows) != len(test) or any(
                (row["text"], row["label"]) != (reference["text"], reference["label"])
                for row, reference in zip(rows, test)):
            raise ValueError(f"Predictions do not match the original test order: {path}")
    backup = output / "previous_shared_outputs"
    backup.mkdir(exist_ok=True)
    for name in ["preds_rnn.csv", "preds_lstm.csv", "negation_summary.csv", "negation_accuracy.png"]:
        current = ROOT / "results" / name
        if current.is_file() and not (backup / name).exists():
            shutil.copy2(current, backup / name)
    for name in ("rnn", "lstm"):
        shutil.copy2(source / f"preds_{name}.csv", ROOT / "results" / f"preds_{name}.csv")
    run_python("error_analysis.py", [])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "b_fixed15")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument("--no-publish", action="store_true")
    parser.add_argument("--skip-diagnostics", action="store_true")
    args = parser.parse_args()
    if args.num_threads < 1:
        parser.error("num-threads must be positive")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("MPLBACKEND", "Agg")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    design = {"epochs": EPOCHS, "early_stopping": False,
              "primary_endpoint": "final_epoch", "seeds": SEEDS,
              "dropout_candidates": [0.0, 0.2, 0.5], "hidden_sizes": WIDTHS,
              "regularization_candidates": ["none", "l1", "l2"],
              "regularization_lambdas": LAMBDAS,
              "regularization_scope": "encoder+classifier matrix weights only; exclude embeddings/biases",
              "l1_objective": "BCE + lambda * sum(abs(W))",
              "l2_objective": "BCE + lambda/2 * sum(W**2)",
              "adam_weight_decay": 0.0, "selection_rule": SELECTION_RULE,
              "confirmation_seeds": CONFIRMATION_SEEDS,
              "confirmation_used_for_selection": False}
    manifest_path = output / "stages.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        if manifest["design"] != design:
            raise ValueError("Existing staged protocol differs; choose another output directory")
    else:
        manifest = {"schema_version": 1, "created_at_utc": timestamp(),
                    "design": design, "primary_endpoint": "final_epoch", "epochs": EPOCHS,
                    "seeds": SEEDS, "selection_rule": SELECTION_RULE,
                    "regularization_scope": design["regularization_scope"],
                    "stages": [], "decisions": {}}
    configs = initial_configs()
    stage1 = {"id": "stage1", "name": "architecture_and_dropout",
              "config_ids": list(configs)}
    manifest["stages"] = [stage1]
    write_json(output / "configs.json", configs)
    write_json(manifest_path, manifest)
    train(output, stage1["config_ids"], SEEDS, args.device, args.num_threads)
    dropout_candidates = [key for key in configs if configs[key]["kind"] == "lstm"]
    choice = validation_selection(output, dropout_candidates)
    dropout = configs[choice["selected_config_id"]]["dropout"]
    choice["selected_dropout"] = dropout
    manifest["decisions"]["dropout"] = choice
    print(f"VALIDATION SELECTION: dropout={dropout}", flush=True)

    size_configs = []
    for hidden in WIDTHS:
        key = f"lstm_h{hidden}_d{dropout_suffix(dropout)}"
        configs[key] = base_config("lstm", hidden, dropout)
        size_configs.append(key)
    manifest["stages"].append({"id": "stage2", "name": "lstm_width", "config_ids": size_configs})
    write_json(output / "configs.json", configs)
    write_json(manifest_path, manifest)
    train(output, size_configs, SEEDS, args.device, args.num_threads)
    choice = validation_selection(output, size_configs)
    size_control = choice["selected_config_id"]
    hidden = configs[size_control]["hidden_size"]
    choice["selected_hidden_size"] = hidden
    manifest["decisions"]["size"] = choice
    print(f"VALIDATION SELECTION: hidden_size={hidden}", flush=True)

    regularization_configs = [size_control]
    for kind in ("l1", "l2"):
        for strength in LAMBDAS:
            key = f"{size_control}_{kind}_{strength:.0e}"
            configs[key] = {**base_config("lstm", hidden, dropout),
                            "regularization": kind, "reg_lambda": strength}
            regularization_configs.append(key)
    manifest["stages"].append({"id": "stage3", "name": "l1_l2", "config_ids": regularization_configs})
    write_json(output / "configs.json", configs)
    write_json(manifest_path, manifest)
    train(output, regularization_configs, SEEDS, args.device, args.num_threads)
    choice = validation_selection(output, regularization_configs)
    selected = choice["selected_config_id"]
    manifest["decisions"]["regularization"] = choice
    manifest["selected_config_id"] = selected
    manifest["selection_frozen_before_test"] = True
    manifest["selection_frozen_at_utc"] = timestamp()
    confirmation_configs = list(dict.fromkeys([selected, size_control]))
    manifest["confirmation"] = {"config_ids": confirmation_configs,
                                "seeds": CONFIRMATION_SEEDS,
                                "selection_uses_confirmation": False}
    write_json(manifest_path, manifest)
    print(f"FROZEN VALIDATION SELECTION: {selected}; confirm on new seeds", flush=True)
    train(output, confirmation_configs, CONFIRMATION_SEEDS, args.device, args.num_threads)

    # No stage selects candidates or changes hyperparameters after this point.
    train(output, list(configs), SEEDS, args.device, args.num_threads, evaluate=True)
    train(output, confirmation_configs, CONFIRMATION_SEEDS,
          args.device, args.num_threads, evaluate=True)
    if not args.skip_diagnostics:
        benchmark_configs = list(dict.fromkeys(stage1["config_ids"] + size_configs + [selected]))
        run_python("gradient_probe.py", [
            "--output-dir", output, "--device", args.device,
            "--num-threads", args.num_threads, "--checkpoint-name", "checkpoint_final.pt",
            "--benchmark-configs", *benchmark_configs])
    audit = ROOT / "results" / "b" / "baseline_audit.json"
    if audit.is_file():
        shutil.copy2(audit, output / "baseline_audit.json")
    run_python("summarize_staged.py", ["--output-dir", output])
    if not args.no_publish:
        publish_predictions(output)
    manifest["complete"] = True
    manifest["completed_at_utc"] = timestamp()
    manifest["published_shared_predictions"] = not args.no_publish
    manifest["runner_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    write_json(manifest_path, manifest)
    print(f"COMPLETE: {len(configs) * len(SEEDS)} selection runs + "
          f"{len(confirmation_configs) * len(CONFIRMATION_SEEDS)} confirmation runs; {output}", flush=True)


if __name__ == "__main__":
    main()
