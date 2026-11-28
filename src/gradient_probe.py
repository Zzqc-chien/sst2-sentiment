"""Diagnose temporal gradients and benchmark trained sequence classifiers.

The diagnostic uses fixed validation sentences and exact trained recurrent
weights. It verifies manually unrolled logits against the packed model before
measuring d(classification loss)/d(hidden state). Neither diagnostic nor timing
is used for model selection. Example:

    python src/gradient_probe.py --output-dir results/b --device auto
"""

import argparse
import csv
import hashlib
import json
import platform
import statistics
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from neural import PAD_ID, encode_text, load_checkpoint, tokenize


ROOT = Path(__file__).resolve().parent.parent
PROBE_CONFIGS = ("rnn_h128_d0", "lstm_h128_d0")
BENCH_CONFIGS = PROBE_CONFIGS + ("rnn_h304_d0", "lstm_h128_d02", "lstm_h128_d05")


def manual_unroll(model, input_ids):
    """Return one sentence's scalar logit and its true-token h/c states.

    States stay in the computation graph. This explicit expansion is for the
    diagnostic only; training and benchmarks use the original packed encoder.
    """
    encoder = model.encoder
    if encoder.num_layers != 1 or encoder.bidirectional:
        raise ValueError("The diagnostic supports single-layer unidirectional models")
    if model.training:
        raise ValueError("Put the model in eval mode before the diagnostic")
    if input_ids.ndim != 1 or input_ids.numel() == 0:
        raise ValueError("input_ids must be a nonempty, unpadded 1-D sentence")
    embedded = model.embedding(input_ids)
    hidden = embedded.new_zeros(encoder.hidden_size)
    cell = embedded.new_zeros(encoder.hidden_size)
    hidden_states, cell_states = [], []
    for word in embedded:
        gates = F.linear(word, encoder.weight_ih_l0, encoder.bias_ih_l0)
        gates = gates + F.linear(hidden, encoder.weight_hh_l0, encoder.bias_hh_l0)
        if model.kind == "rnn":
            hidden = torch.tanh(gates)
        elif model.kind == "lstm":
            input_gate, forget_gate, candidate, output_gate = gates.chunk(4)
            cell = torch.sigmoid(forget_gate) * cell
            cell = cell + torch.sigmoid(input_gate) * torch.tanh(candidate)
            hidden = torch.sigmoid(output_gate) * torch.tanh(cell)
            cell_states.append(cell)
        else:
            raise ValueError(f"Unsupported model kind: {model.kind}")
        hidden_states.append(hidden)
    logit = model.classifier(model.dropout(hidden.unsqueeze(0))).reshape(())
    return logit, hidden_states, cell_states


def sentence_gradients(model, input_ids, label, atol=None, rtol=None):
    """Measure temporal derivatives only after checking forward equivalence."""
    model.eval()
    # CPU float64 is the standard diagnostic path. Keep float32 tolerances for
    # small correctness tests and explicit callers, without weakening either.
    is_double = next(model.parameters()).dtype == torch.float64
    if atol is None:
        atol = 1e-9 if is_double else 2e-5
    if rtol is None:
        rtol = 1e-8 if is_double else 2e-4
    with torch.no_grad():
        length = torch.tensor([input_ids.numel()], dtype=torch.long)
        reference = model(input_ids.unsqueeze(0), length).reshape(())
    logit, hidden_states, cell_states = manual_unroll(model, input_ids)
    torch.testing.assert_close(logit.detach(), reference, atol=atol, rtol=rtol)
    target = logit.new_tensor(float(label))
    loss = F.binary_cross_entropy_with_logits(logit, target)
    states = hidden_states + cell_states
    gradients = torch.autograd.grad(loss, states, retain_graph=False)
    hidden_norms = [float(g.detach().norm().cpu()) for g in gradients[:len(hidden_states)]]
    cell_norms = [float(g.detach().norm().cpu()) for g in gradients[len(hidden_states):]]
    hidden_denominator = max(hidden_norms[-1], 1e-30)
    cell_denominator = max(cell_norms[-1], 1e-30) if cell_norms else None
    values = []
    for position, norm in enumerate(hidden_norms):
        values.append({
            "time_step": position,
            "distance_to_end": len(hidden_norms) - 1 - position,
            "hidden_gradient_norm": norm,
            "hidden_gradient_relative": norm / hidden_denominator,
            "cell_gradient_norm": cell_norms[position] if cell_norms else "",
            "cell_gradient_relative": cell_norms[position] / cell_denominator if cell_norms else "",
        })
    return values, {
        "forward_absolute_error": float((logit.detach() - reference).abs().cpu()),
        "logit": float(logit.detach().cpu()),
        "loss": float(loss.detach().cpu()),
        "label": int(label),
        "pred": int(logit.detach().item() >= 0),
        "equivalence_atol": atol,
        "equivalence_rtol": rtol,
    }


def read_validation():
    with (ROOT / "data" / "validation.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def pick_long_sentences(validation, max_length, count):
    """Use longest untruncated validation sequences; tie break by source row."""
    eligible = [(i, len(tokenize(row["text"]))) for i, row in enumerate(validation)
                if 1 <= len(tokenize(row["text"])) <= max_length]
    return sorted(eligible, key=lambda pair: (-pair[1], pair[0]))[:count]


def temporal_probe(output_dir, device, seeds, sample_count, configs=PROBE_CONFIGS,
                   checkpoint_name="checkpoint.pt"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    validation = read_validation()
    rows, metadata, selected = [], [], None
    checkpoint_sources = []
    reference_vocab = None
    reference_max_length = None
    reference_hidden_size = None
    config_kinds = {}
    if len(configs) != 2:
        raise ValueError("The temporal probe requires exactly one RNN and one LSTM configuration")
    for config_id in configs:
        for seed in seeds:
            checkpoint_path = output_dir / "runs" / f"{config_id}_seed{seed}" / checkpoint_name
            model, checkpoint = load_checkpoint(checkpoint_path, device)
            config_kinds[config_id] = model.kind
            if reference_hidden_size is None:
                reference_hidden_size = model.encoder.hidden_size
            if model.encoder.hidden_size != reference_hidden_size:
                raise ValueError("Temporal hidden-state comparison requires the same hidden size")
            training_dtype = str(next(iter(checkpoint["state_dict"].values())).dtype)
            training_device = checkpoint["config"].get("device", "not recorded")
            # Promote the stored float32 values exactly to double, retaining
            # trained weights while stabilizing comparisons of long unrolls.
            # This affects this diagnostic only, never prediction or timing.
            model = model.to(dtype=torch.float64)
            checkpoint_sources.append({
                "config_id": config_id, "seed": seed,
                "checkpoint_name": checkpoint_name,
                "checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
                "training_device": training_device, "training_dtype": training_dtype,
            })
            if selected is None:
                reference_vocab = checkpoint["vocab"]
                reference_max_length = checkpoint["max_length"]
                selected = pick_long_sentences(validation, reference_max_length, sample_count)
                if not selected:
                    raise ValueError("No untruncated validation sentences available")
            if checkpoint["vocab"] != reference_vocab or checkpoint["max_length"] != reference_max_length:
                raise ValueError("Temporal comparison requires identical vocabularies and truncation")
            for sample_id, length in selected:
                sample = validation[sample_id]
                ids = torch.tensor(encode_text(sample["text"], checkpoint["vocab"],
                                               checkpoint["max_length"]), device=device)
                values, info = sentence_gradients(model, ids, sample["label"])
                info.update(config_id=config_id, seed=seed, sample_id=sample_id, length=length)
                info.update(probe_device=str(device), probe_dtype=str(next(model.parameters()).dtype),
                            training_device=training_device, training_dtype=training_dtype)
                metadata.append(info)
                for value in values:
                    rows.append({"config_id": config_id, "seed": seed,
                                 "sample_id": sample_id, "length": length, **value})
            del model

    if set(config_kinds.values()) != {"rnn", "lstm"}:
        raise ValueError("The temporal probe requires one RNN and one LSTM configuration")

    diagnostics = output_dir / "diagnostics"
    write_csv(diagnostics / "temporal_gradients.csv", rows)
    write_csv(diagnostics / "temporal_probe_samples.csv", metadata)
    frame = pd.DataFrame(rows)
    summaries, seed_summaries = [], []
    for state in ("hidden", "cell"):
        col = f"{state}_gradient_relative"
        values = frame.assign(value=pd.to_numeric(frame[col], errors="coerce")).dropna(subset=["value"])
        for (config_id, seed, distance), group in values.groupby(["config_id", "seed", "distance_to_end"]):
            seed_summaries.append({"state": state, "config_id": config_id, "seed": int(seed),
                                   "distance_to_end": int(distance), "n_sentences": len(group),
                                   "median": float(group.value.median()),
                                   "q25": float(group.value.quantile(.25)),
                                   "q75": float(group.value.quantile(.75))})
        for (config_id, distance), group in values.groupby(["config_id", "distance_to_end"]):
            summaries.append({"state": state, "config_id": config_id,
                              "distance_to_end": int(distance), "n_observations": len(group),
                              "median": float(group.value.median()),
                              "q25": float(group.value.quantile(.25)),
                              "q75": float(group.value.quantile(.75))})
    write_csv(diagnostics / "temporal_gradient_summary.csv", summaries)
    write_csv(diagnostics / "temporal_gradient_seed_summary.csv", seed_summaries)
    figures = output_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    seed_summary = pd.DataFrame(seed_summaries)
    fig, axes = plt.subplots(2, 2, figsize=(11, 6), sharex="col",
                             gridspec_kw={"height_ratios": [4, 1]})
    for column, state in enumerate(("hidden", "cell")):
        ax, support_ax = axes[0, column], axes[1, column]
        for config_id, group in seed_summary[seed_summary.state == state].groupby("config_id"):
            pivot = group.pivot(index="distance_to_end", columns="seed", values="median").sort_index()
            x = pivot.index.to_numpy()
            median = pivot.median(axis=1).to_numpy()
            lower, upper = pivot.min(axis=1).to_numpy(), pivot.max(axis=1).to_numpy()
            line, = ax.plot(x, np.maximum(median, 1e-30), label=config_id, linewidth=2)
            for seed in pivot.columns:
                ax.plot(x, np.maximum(pivot[seed].to_numpy(), 1e-30),
                        color=line.get_color(), alpha=.3, linewidth=.8)
            ax.fill_between(x, np.maximum(lower, 1e-30), np.maximum(upper, 1e-30),
                            color=line.get_color(), alpha=.12)
        ax.set_yscale("log")
        ax.set_ylabel("Gradient norm / final-state gradient norm")
        ax.set_title("Hidden-state gradient" if state == "hidden" else "LSTM cell-state gradient")
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
        # The selected sentences are identical for every seed and model. Show
        # genuine sentence support, rather than multiplying it by seed count.
        support = seed_summary[(seed_summary.state == state) &
                               (seed_summary.config_id == (configs[0] if state == "hidden" else
                                next(config for config in configs if config_kinds[config] == "lstm"))) &
                               (seed_summary.seed == seeds[0])].sort_values("distance_to_end")
        support_ax.step(support.distance_to_end.to_numpy(), support.n_sentences.to_numpy(),
                        where="mid", color="0.4")
        support_ax.set_ylabel("Sentences")
        support_ax.set_xlabel("Steps before final token")
        support_ax.set_ylim(0, len(selected) + 1)
        support_ax.grid(alpha=.2)
    fig.suptitle("Per-seed sentence medians: thin lines; median and range across seeds: bold/shaded")
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(figures / f"temporal_gradients.{suffix}", dpi=200)
    plt.close(fig)
    protocol = {
        "split": "validation", "selection": "longest untruncated sentences; ties by original row id",
        "sample_ids": [sample_id for sample_id, _ in selected],
        "sample_lengths": [length for _, length in selected], "seeds": seeds,
        "configs": list(configs), "checkpoint_name": checkpoint_name,
        "max_length": reference_max_length, "hidden_size": reference_hidden_size,
        "probe_device": str(device), "probe_dtype": "torch.float64",
        "checkpoint_sources": checkpoint_sources,
        "validation_sha256": hashlib.sha256((ROOT / "data" / "validation.csv").read_bytes()).hexdigest(),
        "forward_max_absolute_error": max(row["forward_absolute_error"] for row in metadata),
        "forward_equivalence_atol": 1e-9, "forward_equivalence_rtol": 1e-8,
        "precision_scope": "Diagnostic promotes stored trained weights exactly to float64 and compares manual vs packed paths at that precision; training, official predictions, and inference benchmarks remain unchanged.",
        "normalization": "Each sentence/state path is divided by its own final-token gradient norm",
        "aggregation": "First take the median over sentences separately in each seed. Main plot shows individual seed medians, their median, and min-max range; not confidence intervals.",
        "raw_distribution": "temporal_gradient_summary.csv additionally describes pooled sentence-seed median/IQR, without treating these as independent training replicates",
        "support": "Fewer sentences contribute at greater distances; per-distance n_sentences is saved in temporal_gradient_seed_summary.csv and shown below each plot. n_observations in the pooled summary counts sentence-seed pairs.",
        "scope": "Trained-model diagnostic, not a causal proof and not used for tuning",
        "zero_handling": "Raw zeros retained; plots floor at 1e-30 for logarithmic display",
    }
    (diagnostics / "temporal_probe_protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    print(f"Temporal probe: {len(selected)} sentences x {len(seeds)} seeds x 2 models", flush=True)
    print(f"Max unroll/fused error: {protocol['forward_max_absolute_error']:.3g}", flush=True)


def synchronize(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def time_forward(model, input_ids, lengths, warmup=10, repeats=30):
    """Time model forward only, with input tensors already resident in memory."""
    if warmup < 1 or repeats < 2:
        raise ValueError("Use at least one warmup and two repeated measurements")
    model.eval()
    elapsed = []
    with torch.inference_mode():
        for _ in range(warmup):
            model(input_ids, lengths)
        synchronize(input_ids.device)
        for _ in range(repeats):
            synchronize(input_ids.device)
            start = time.perf_counter()
            model(input_ids, lengths)
            synchronize(input_ids.device)
            elapsed.append(time.perf_counter() - start)
    return elapsed


def benchmark(output_dir, device, seed, warmup, repeats, configs=BENCH_CONFIGS,
              checkpoint_name="checkpoint.pt"):
    validation = read_validation()
    records, measurements, input_specs, checkpoint_sources = [], [], [], []
    reference_vocab, reference_max_length = None, None
    median_id = sorted(range(len(validation)),
                       key=lambda i: (len(tokenize(validation[i]["text"])), i))[len(validation) // 2]
    batches = {1: [median_id], 64: list(range(min(64, len(validation))))}
    for config_id in configs:
        path = output_dir / "runs" / f"{config_id}_seed{seed}" / checkpoint_name
        model, checkpoint = load_checkpoint(path, device)
        checkpoint_sources.append({"config_id": config_id, "seed": seed,
                                   "checkpoint_name": checkpoint_name,
                                   "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        if reference_vocab is None:
            reference_vocab, reference_max_length = checkpoint["vocab"], checkpoint["max_length"]
        if checkpoint["vocab"] != reference_vocab or checkpoint["max_length"] != reference_max_length:
            raise ValueError("Benchmark models must use identical text preprocessing")
        for requested_batch_size, ids in batches.items():
            encoded = [torch.tensor(encode_text(validation[i]["text"], reference_vocab,
                                               reference_max_length), dtype=torch.long) for i in ids]
            lengths = torch.tensor([len(sentence) for sentence in encoded], dtype=torch.long)
            padded = torch.nn.utils.rnn.pad_sequence(encoded, batch_first=True, padding_value=PAD_ID).to(device)
            times = time_forward(model, padded, lengths, warmup, repeats)
            median_seconds = statistics.median(times)
            records.append({"config_id": config_id, "seed": seed, "batch_size": len(ids),
                            "median_ms": median_seconds * 1000,
                            "q25_ms": float(np.quantile(times, .25)) * 1000,
                            "q75_ms": float(np.quantile(times, .75)) * 1000,
                            "sentences_per_second": len(ids) / median_seconds,
                            "padded_length": padded.shape[1],
                            "true_tokens": int(lengths.sum()), "device": str(device),
                            "dtype": str(next(model.parameters()).dtype),
                            "num_threads": torch.get_num_threads(), "repeats": repeats})
            measurements.extend({"config_id": config_id, "batch_size": len(ids),
                                 "repeat": i, "milliseconds": value * 1000}
                                for i, value in enumerate(times))
            if config_id == configs[0]:
                input_specs.append({"requested_batch_size": requested_batch_size,
                                    "sample_ids": ids, "lengths": lengths.tolist()})
        del model
    diagnostics = output_dir / "diagnostics"
    write_csv(diagnostics / "inference_benchmark.csv", records)
    write_csv(diagnostics / "inference_benchmark_repeats.csv", measurements)
    protocol = {
        "seed": seed, "split": "validation", "inputs": input_specs,
        "configs": list(configs), "checkpoint_name": checkpoint_name,
        "checkpoint_sources": checkpoint_sources,
        "warmup": warmup, "repeats": repeats, "torch_version": torch.__version__,
        "platform": platform.platform(), "processor": platform.processor(),
        "device": str(device), "num_threads": torch.get_num_threads(),
        "accelerator_name": torch.cuda.get_device_name(device) if torch.device(device).type == "cuda" else None,
        "scope": "Wall time of model forward, including packing and framework dispatch; input tensors already resident",
        "excluded": ["model loading", "CSV reading", "tokenization", "host-to-device input transfer"],
        "synchronization": "CUDA synchronize before and after each timed call when CUDA is used",
        "note": "B=1 is latency; B=64 is throughput. Results describe this hardware/input workload only.",
    }
    (diagnostics / "inference_benchmark_protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    print(f"Inference benchmark: {len(records)} configurations/batch sizes", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "b")
    parser.add_argument("--device", default="auto", help="inference benchmark device: auto, cpu, cuda, ...")
    parser.add_argument("--probe-device", default="cpu",
                        help="temporal diagnostic device (default CPU); diagnostic always uses float64")
    parser.add_argument("--checkpoint-name", default="checkpoint.pt",
                        help="checkpoint filename within each run, e.g. checkpoint_final.pt")
    parser.add_argument("--probe-configs", nargs=2, default=list(PROBE_CONFIGS),
                        help="one same-width RNN and one LSTM configuration for temporal diagnostics")
    parser.add_argument("--benchmark-configs", nargs="+", default=list(BENCH_CONFIGS),
                        help="configurations included in the inference benchmark")
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--probe-samples", type=int, default=32)
    parser.add_argument("--benchmark-seed", type=int, default=42)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--skip-probe", action="store_true")
    parser.add_argument("--skip-benchmark", action="store_true")
    args = parser.parse_args()
    if args.probe_samples < 1 or args.num_threads < 1:
        parser.error("probe-samples and num-threads must be positive")
    torch.set_num_threads(args.num_threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not args.skip_probe:
        temporal_probe(args.output_dir, torch.device(args.probe_device), args.seeds, args.probe_samples,
                       tuple(args.probe_configs), args.checkpoint_name)
    if not args.skip_benchmark:
        benchmark(args.output_dir, device, args.benchmark_seed, args.warmup, args.repeats,
                  tuple(args.benchmark_configs), args.checkpoint_name)


if __name__ == "__main__":
    main()
