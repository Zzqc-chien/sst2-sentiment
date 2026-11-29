"""Train one frozen-GloVe last-state control, reusing the completed fine-tuned run.

Run: python src/run_frozen_glove.py
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

from train_neural import ROOT, hash_file, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control-run", type=Path,
                        default=ROOT / "results/pretrained_pooling_seed42/runs/glove_last_seed42")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/glove_freeze_seed42")
    args = parser.parse_args()
    control_dir = args.control_run.resolve()
    control = json.loads((control_dir / "config.json").read_text())
    control_metrics = json.loads((control_dir / "metrics.json").read_text())
    if not control_metrics.get("test_evaluated") or not control_metrics["embedding_metadata"]["trainable"]:
        raise ValueError("Control must be a completed, evaluated fine-tuned embedding run")
    if (control["pooling"], control["embedding_source"], control["max_epochs"], control["early_stopping"]) != (
            "last", "glove", 15, False):
        raise ValueError("Expected the last-state GloVe control with 15 fixed epochs")
    if control["learning_rate"] != .001 or control["batch_size"] != 64 or control["clip_grad_norm"] != 1.0:
        raise ValueError("The reused control does not match the current trainer constants")
    if hash_file(Path(control["embedding_path"])) != control["embedding_sha256"]:
        raise ValueError("GloVe source differs from the reused control")
    config = {name: control[name] for name in (
        "kind", "hidden_size", "dropout", "regularization", "reg_lambda",
        "embedding_dim", "embedding_source", "embedding_path", "pooling")}
    config["trainable_embeddings"] = False
    configs = {"glove_last_frozen": config}
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    config_path = output / "configs.json"
    if config_path.exists() and json.loads(config_path.read_text()) != configs:
        raise ValueError("Existing frozen configuration differs; use a new output directory")
    write_json(config_path, configs)
    protocol = {
        "study": "Frozen versus fine-tuned GloVe, last hidden state only",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": control["seed"], "primary_endpoint": "final_epoch",
        "secondary_endpoint": "best_validation_checkpoint",
        "control_run": str(control_dir),
        "control_artifact_sha256": {name: hash_file(control_dir / name) for name in
                                    ("config.json", "metrics.json", "history.csv", "predictions_final.csv")},
        "treatment": configs,
        "freeze_scope": "entire embedding table, including unmatched random rows and UNK",
        "test_policy": "One prespecified treatment. Train without parsing test; evaluate after all 15 epochs. No test-led selection.",
        "limitations": "One reused-control seed, reused test set; descriptive exploratory comparison.",
    }
    protocol_path = output / "protocol.json"
    if protocol_path.exists():
        existing = json.loads(protocol_path.read_text())
        for field in ("seed", "control_run", "control_artifact_sha256", "treatment"):
            if existing[field] != protocol[field]:
                raise ValueError(f"Existing frozen protocol differs in {field}")
    else:
        write_json(protocol_path, protocol)
    shared_hashes = {path: hash_file(path) for path in (ROOT / "results").glob("preds_*.csv")}
    command = [sys.executable, str(ROOT / "src/train_neural.py"), "--config-file", str(config_path),
               "--configs", "glove_last_frozen", "--seeds", str(control["seed"]),
               "--epochs", "15", "--no-early-stopping", "--device", control["device"],
               "--num-threads", str(control["num_threads"]), "--output-dir", str(output)]
    subprocess.run(command + ["--defer-test"], check=True)
    subprocess.run(command + ["--evaluate-only"], check=True)
    subprocess.run([sys.executable, str(ROOT / "src/summarize_frozen_glove.py"),
                    "--output-dir", str(output), "--control-run", str(control_dir)], check=True)
    if any(hash_file(path) != digest for path, digest in shared_hashes.items()):
        raise RuntimeError("Shared predictions unexpectedly changed")
    print(f"Frozen-GloVe comparison complete: {output}; shared predictions unchanged", flush=True)


if __name__ == "__main__":
    main()
