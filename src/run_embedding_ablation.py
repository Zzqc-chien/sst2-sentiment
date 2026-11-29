"""Run the prespecified GloVe x mean-pooling pilot without changing shared outputs.

python src/run_embedding_ablation.py --glove-path data/pretrained/glove.6B.100d.txt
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
    parser.add_argument("--glove-path", type=Path, default=ROOT / "data/pretrained/glove.6B.100d.txt")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/pretrained_pooling_seed42")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if len(set(args.seeds)) != 1:
        parser.error("This pilot reports one seed; run additional seeds in separate output directories")
    glove_path = args.glove_path.resolve()
    if not glove_path.is_file():
        parser.error(f"Download and extract Stanford glove.6B.100d.txt first: {glove_path}")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    configs = {}
    for pooling in ("last", "mean"):
        for source in ("random", "glove"):
            config = {"kind": "lstm", "hidden_size": 128, "dropout": .5,
                      "regularization": "none", "reg_lambda": 0.0,
                      "embedding_dim": 100, "embedding_source": source, "pooling": pooling}
            if source == "glove":
                config["embedding_path"] = str(glove_path)
            configs[f"{source}_{pooling}"] = config
    configs_path = output / "configs.json"
    if configs_path.exists() and json.loads(configs_path.read_text()) != configs:
        raise ValueError("Existing ablation configurations differ; use a new output directory")
    write_json(configs_path, configs)
    protocol = {
        "study": "2x2 GloVe initialization x mean pooling pilot",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seeds": list(dict.fromkeys(args.seeds)), "smoke": args.smoke,
        "factors": {"embedding_source": ["random", "glove"], "pooling": ["last", "mean"]},
        "fixed": {"kind": "lstm", "hidden_size": 128, "dropout": .5,
                  "embedding_dim": 100, "trainable_embeddings": True, "regularization": "none",
                  "epochs": 2 if args.smoke else 15, "learning_rate": .001, "batch_size": 64,
                  "vocab_min_freq": 2, "max_vocab": 20000, "max_length": 128},
        "primary_endpoint": "final_epoch", "secondary_endpoint": "best_validation_checkpoint",
        "test_policy": "All four configurations frozen before training; evaluate only after all training completes. No test-led selection.",
        "limitations": "Single-seed pilot by default; reused test set; descriptive comparisons only. Vocabulary is unchanged, so UNK rate does not fall merely by loading GloVe.",
        "pretrained_source": {"path": str(glove_path), "sha256": hash_file(glove_path),
                              "url": "https://downloads.cs.stanford.edu/nlp/data/glove.6B.zip",
                              "member": "glove.6B.100d.txt"},
    }
    protocol_path = output / "protocol.json"
    if not protocol_path.exists():
        write_json(protocol_path, protocol)
    else:
        existing = json.loads(protocol_path.read_text())
        for key in ("seeds", "smoke", "factors", "fixed", "pretrained_source"):
            if existing[key] != protocol[key]:
                raise ValueError(f"Existing protocol differs in {key}; use a new output directory")
    shared_outputs = list((ROOT / "results").glob("preds_*.csv"))
    shared_hashes = {str(path): hash_file(path) for path in shared_outputs}
    command = [sys.executable, str(ROOT / "src/train_neural.py"), "--config-file", str(configs_path),
               "--seeds", *map(str, args.seeds), "--epochs", "15", "--no-early-stopping",
               "--device", args.device, "--num-threads", str(args.num_threads),
               "--output-dir", str(output)]
    subprocess.run(command + ["--defer-test"] + (["--smoke"] if args.smoke else []), check=True)
    subprocess.run(command + ["--evaluate-only"], check=True)
    subprocess.run([sys.executable, str(ROOT / "src/summarize_embedding_ablation.py"),
                    "--output-dir", str(output), "--seed", str(args.seeds[0])], check=True)
    if any(hash_file(Path(path)) != digest for path, digest in shared_hashes.items()):
        raise RuntimeError("Shared predictions unexpectedly changed")
    print(f"Ablation complete: {output}; shared predictions unchanged", flush=True)


if __name__ == "__main__":
    main()
