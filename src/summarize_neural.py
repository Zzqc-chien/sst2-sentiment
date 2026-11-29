"""Summarize the predeclared neural experiments and prepare C's handoff.

Run after training:
    python src/summarize_neural.py --output-dir results/b

The default requires all five configurations and all three seeds.  A partial
report needs an explicit --allow-incomplete and never publishes team predictions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from error_analysis import NEGATION


ROOT = Path(__file__).resolve().parent.parent
CONFIGS = [
    "rnn_h128_d0", "lstm_h128_d0", "rnn_h304_d0",
    "lstm_h128_d02", "lstm_h128_d05",
]
MODEL_SETTINGS = {
    "rnn_h128_d0": ("rnn", 128, 0.0),
    "lstm_h128_d0": ("lstm", 128, 0.0),
    "rnn_h304_d0": ("rnn", 304, 0.0),
    "lstm_h128_d02": ("lstm", 128, 0.2),
    "lstm_h128_d05": ("lstm", 128, 0.5),
}
LABELS = {
    "rnn_h128_d0": "RNN h=128, p=0",
    "lstm_h128_d0": "LSTM h=128, p=0",
    "rnn_h304_d0": "RNN h=304, p=0",
    "lstm_h128_d02": "LSTM h=128, p=0.2",
    "lstm_h128_d05": "LSTM h=128, p=0.5",
}
COLORS = {name: plt.get_cmap("tab10")(i) for i, name in enumerate(CONFIGS)}
SUMMARY_METRICS = [
    "best_val_accuracy", "best_val_loss", "test_accuracy",
    "test_negation_accuracy", "test_no_negation_accuracy", "best_epoch",
    "train_seconds", "epoch_seconds_median",
]
PARAMETER_FIELDS = [
    "embedding_params", "recurrent_params", "classifier_params",
    "non_embedding_params", "total_params",
]


def markdown_table(frame: pd.DataFrame) -> str:
    """Write Markdown without requiring pandas' optional tabulate dependency."""
    def escape(value):
        return str(value).replace("|", "\\|").replace("\n", " ")

    columns = list(frame.columns)
    rows = ["| " + " | ".join(map(escape, columns)) + " |",
            "| " + " | ".join("---" for _ in columns) + " |"]
    rows.extend("| " + " | ".join(escape(v) for v in row) + " |"
                for row in frame.itertuples(index=False, name=None))
    return "\n".join(rows)


def save_figure(fig, directory: Path, stem: str):
    fig.tight_layout()
    fig.savefig(directory / f"{stem}.png", dpi=220, bbox_inches="tight")
    fig.savefig(directory / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def read_predictions(path: Path, test: pd.DataFrame) -> pd.DataFrame:
    frame = pd.read_csv(path, keep_default_na=False)
    required = {"text", "label", "pred"}
    if not required.issubset(frame):
        raise ValueError(f"{path}: missing prediction columns {required - set(frame)}")
    if len(frame) != len(test) or not frame.text.equals(test.text):
        raise ValueError(f"{path}: texts/row order do not match the test set")
    for field in ("label", "pred"):
        values = pd.to_numeric(frame[field], errors="raise")
        if not values.isin([0, 1]).all():
            raise ValueError(f"{path}: {field} must contain only 0/1")
        frame[field] = values.astype(int)
    if not frame.label.equals(test.label.astype(int)):
        raise ValueError(f"{path}: labels do not match the test set")
    if "row_id" in frame and not np.array_equal(frame.row_id, np.arange(len(test))):
        raise ValueError(f"{path}: row_id is not the original zero-based row order")
    if "prob_positive" in frame:
        prob = pd.to_numeric(frame.prob_positive, errors="raise")
        if not np.isfinite(prob).all() or not prob.between(0, 1).all():
            raise ValueError(f"{path}: invalid positive probabilities")
    return frame


def load_runs(output: Path, seeds: list[int], test: pd.DataFrame, allow_incomplete: bool):
    expected = {(name, seed) for name in CONFIGS for seed in seeds}
    runs = {}
    shared_protocol = None
    initial_embeddings = {}
    varying_fields = {"config_id", "seed", "kind", "hidden_size", "dropout"}
    for path in sorted((output / "runs").glob("*/metrics.json")):
        metric = json.loads(path.read_text())
        key = (metric["config_id"], int(metric["seed"]))
        if key not in expected:
            continue
        if key in runs:
            raise ValueError(f"Duplicate run {key}: {path}")
        if metric.get("complete") is not True:
            raise ValueError(f"{path}: run is not explicitly marked complete")
        config_path = path.parent / "config.json"
        config = json.loads(config_path.read_text())
        if config.get("smoke") is not False:
            raise ValueError(f"{config_path}: smoke or unspecified-smoke runs cannot enter a formal report")
        fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
        if metric.get("config_fingerprint") != fingerprint:
            raise ValueError(f"{path}: config fingerprint does not match config.json")
        if (config.get("config_id"), config.get("seed")) != key:
            raise ValueError(f"{path}: config/metric run identifiers disagree")
        if tuple(config.get(field) for field in ["kind", "hidden_size", "dropout"]) != MODEL_SETTINGS[key[0]]:
            raise ValueError(f"{config_path}: model settings do not match the declared configuration name")
        if (config.get("embedding_dim"), config.get("num_layers"), config.get("bidirectional")) != (128, 1, False):
            raise ValueError(f"{config_path}: this report expects embedding=128, single-layer unidirectional models")
        for field in ["kind", "hidden_size", "dropout"]:
            if metric.get(field) != config.get(field):
                raise ValueError(f"{path}: config/metric {field} disagree")
        required_provenance = {"data_sha256", "vocab_sha256", "code_sha256", "effective_rows"}
        if not required_provenance.issubset(config):
            raise ValueError(f"{config_path}: missing provenance fields")
        common = {field: value for field, value in config.items() if field not in varying_fields}
        if shared_protocol is None:
            shared_protocol = common
        elif common != shared_protocol:
            changed = sorted(field for field in common.keys() | shared_protocol.keys()
                             if common.get(field) != shared_protocol.get(field))
            raise ValueError(f"{config_path}: mixed experimental protocols ({', '.join(changed)})")
        if config["effective_rows"].get("test") != len(test):
            raise ValueError(f"{config_path}: effective test size disagrees with supplied test data")
        if metric.get("train_sha256") != config["data_sha256"].get("train"):
            raise ValueError(f"{path}: training-data provenance disagrees with config.json")
        embedding_hash = metric.get("initial_embedding_sha256")
        if not embedding_hash:
            raise ValueError(f"{path}: initial embedding provenance is missing")
        if key[1] in initial_embeddings and initial_embeddings[key[1]] != embedding_hash:
            raise ValueError(f"{path}: initial embedding differs across configurations for seed {key[1]}")
        initial_embeddings[key[1]] = embedding_hash
        required_files = ["history.csv", "gradients.csv", "predictions.csv", "checkpoint.pt"]
        if any(not (path.parent / name).is_file() for name in required_files):
            raise ValueError(f"{path.parent}: a required reproducibility artifact is missing")
        missing = set(SUMMARY_METRICS + PARAMETER_FIELDS) - metric.keys()
        if missing:
            raise ValueError(f"{path}: missing metrics {sorted(missing)}")
        history = pd.read_csv(path.parent / "history.csv")
        history_fields = {"epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy"}
        if history.empty or not history_fields.issubset(history):
            raise ValueError(f"{path.parent}: missing or invalid learning history")
        predictions = read_predictions(path.parent / "predictions.csv", test)
        correct = predictions.pred == predictions.label
        negation = test.text.map(lambda text: bool(NEGATION.search(text)))
        for field, mask in [("test_accuracy", np.ones(len(test), dtype=bool)),
                            ("test_negation_accuracy", negation),
                            ("test_no_negation_accuracy", ~negation)]:
            if np.asarray(mask).any():
                actual_accuracy = float(correct[mask].mean())
                if not np.isclose(actual_accuracy, metric[field], atol=1e-7):
                    raise ValueError(f"{path}: stored {field} disagrees with predictions")
        metric["run_dir"] = str(path.parent.resolve())
        runs[key] = {"metrics": metric, "history": history, "predictions": predictions,
                     "path": path.parent, "config": config}
    missing = sorted(expected - runs.keys())
    if missing and not allow_incomplete:
        names = ", ".join(f"{name}/seed={seed}" for name, seed in missing)
        raise SystemExit(f"Incomplete experiment: {len(runs)}/{len(expected)} runs. Missing: {names}. "
                         "Use --allow-incomplete for an explicitly partial report.")
    if not runs:
        raise SystemExit(f"No completed runs found under {output / 'runs'}")
    return runs, missing


def summarize_runs(runs, output: Path):
    frame = pd.DataFrame([run["metrics"] for run in runs.values()])
    frame["config_id"] = pd.Categorical(frame.config_id, categories=CONFIGS, ordered=True)
    frame = frame.sort_values(["config_id", "seed"]).reset_index(drop=True)
    frame.to_csv(output / "runs.csv", index=False)
    grouped = frame.groupby("config_id", observed=True)
    summary = grouped[SUMMARY_METRICS].agg(["mean", "std"])
    summary.columns = [f"{field}_{stat}" for field, stat in summary.columns]
    summary.insert(0, "n_runs", grouped.size())
    summary = summary.reset_index()
    summary.to_csv(output / "summary.csv", index=False)
    for name, group in grouped:
        if any(group[field].nunique() != 1 for field in PARAMETER_FIELDS):
            raise ValueError(f"Parameter counts differ across seeds for {name}")
    parameters = grouped[PARAMETER_FIELDS].first().reset_index()
    parameters.to_csv(output / "parameters.csv", index=False)
    return frame, summary, parameters


def plot_history(runs, configurations, figures: Path, stem: str):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    metrics = [("train_loss", "Training loss (evaluation mode)"),
               ("val_loss", "Validation loss"),
               ("train_accuracy", "Training accuracy (evaluation mode)"),
               ("val_accuracy", "Validation accuracy")]
    for ax, (metric, title) in zip(axes.flat, metrics):
        for config in configurations:
            selected = [run["history"].set_index("epoch")[metric]
                        for (name, _), run in runs.items() if name == config]
            if not selected:
                continue
            for series in selected:
                ax.plot(series.index, series.values, color=COLORS[config], alpha=0.13, lw=0.8)
            # Means and bands use only epochs observed for every seed; the faint
            # individual curves retain the actual early-stopping lengths.
            aligned = pd.concat(selected, axis=1).dropna()
            mean, std = aligned.mean(axis=1), aligned.std(axis=1, ddof=1).fillna(0)
            x = aligned.index.to_numpy()
            ax.plot(x, mean, label=LABELS[config], color=COLORS[config], lw=1.8)
            if len(selected) > 1:
                ax.fill_between(x, mean - std, mean + std, color=COLORS[config], alpha=0.12)
        ax.set(xlabel="Epoch", ylabel=title, title=title)
        ax.grid(alpha=0.2)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Learning curves: faint lines = runs; bands = ±1 seed SD on shared epochs", fontsize=11)
    save_figure(fig, figures, stem)


def plot_gradients(runs, figures: Path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    available = False
    for config in CONFIGS[:2]:
        selected = []
        for (name, _), run in runs.items():
            path = run["path"] / "gradients.csv"
            if name == config and path.is_file():
                grad = pd.read_csv(path)
                if not grad.empty:
                    selected.append(grad.set_index("step"))
        if not selected:
            continue
        available = True
        for ax, metric in zip(axes, ["total_norm_pre_clip", "recurrent_rms"]):
            if any(metric not in frame for frame in selected):
                raise ValueError(f"Missing {metric} in gradient logs for {config}")
            smooth = [frame[metric].rolling(31, min_periods=1).median() for frame in selected]
            for series in smooth:
                ax.plot(series.index, series.clip(lower=1e-16), color=COLORS[config], alpha=0.12, lw=0.7)
            aligned = pd.concat(smooth, axis=1).dropna()
            mean, std = aligned.mean(axis=1), aligned.std(axis=1, ddof=1).fillna(0)
            x = aligned.index.to_numpy()
            ax.plot(x, mean.clip(lower=1e-16), color=COLORS[config], label=LABELS[config])
            if len(selected) > 1:
                ax.fill_between(x, (mean - std).clip(lower=1e-16),
                                (mean + std).clip(lower=1e-16), color=COLORS[config], alpha=0.12)
    if not available:
        plt.close(fig)
        return False
    for ax, title in zip(axes, ["Global parameter gradient L2 norm", "Recurrent parameter gradient RMS"]):
        ax.set(xlabel="Optimizer step", ylabel=title, title=title, yscale="log")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.suptitle("Before clipping; rolling median over 31 steps; bands = ±1 seed SD", fontsize=11)
    save_figure(fig, figures, "training_gradients")
    return True


def plot_accuracy(summary: pd.DataFrame, configurations, figures: Path, stem: str, title: str):
    selected = summary.set_index("config_id").reindex(configurations).dropna(subset=["n_runs"])
    if selected.empty:
        return
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    x = np.arange(len(selected))
    for offset, metric, label, color in [(-0.19, "best_val_accuracy", "Validation", "#5384B4"),
                                        (0.19, "test_accuracy", "Test", "#D78B45")]:
        ax.bar(x + offset, 100 * selected[f"{metric}_mean"], 0.36,
               yerr=100 * selected[f"{metric}_std"].fillna(0), capsize=4, label=label, color=color)
    ax.set(xticks=x, xticklabels=[LABELS[name] for name in selected.index],
           ylabel="Accuracy (%)", title=title, ylim=(0, 100))
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    fig.text(0.5, 0.01, "Error bars: ±1 sample SD across training seeds; not confidence intervals.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save_figure(fig, figures, stem)


def subgroup_results(runs, test: pd.DataFrame, output: Path):
    negation = test.text.map(lambda text: bool(NEGATION.search(text))).to_numpy()
    length = test.text.map(lambda text: len(text.lower().split())).to_numpy()
    subsets = {
        "all": np.ones(len(test), dtype=bool),
        "negation": negation,
        "no_negation": ~negation,
        "length_01_10": length <= 10,
        "length_11_20": (length >= 11) & (length <= 20),
        "length_21_30": (length >= 21) & (length <= 30),
        "length_31_50": (length >= 31) & (length <= 50),
        "length_51_plus": length >= 51,
    }
    rows = []
    for (name, seed), run in runs.items():
        correct = (run["predictions"].pred == test.label).to_numpy()
        for subset, mask in subsets.items():
            rows.append({"config_id": name, "seed": seed, "subset": subset,
                         "n_examples": int(mask.sum()),
                         "accuracy": float(correct[mask].mean()) if mask.any() else np.nan})
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "subgroup_runs.csv", index=False)
    summary = frame.groupby(["config_id", "subset"], sort=False).agg(
        n_examples=("n_examples", "first"), n_runs=("seed", "count"),
        accuracy_mean=("accuracy", "mean"), accuracy_std=("accuracy", "std")).reset_index()
    summary.to_csv(output / "subgroup_summary.csv", index=False)
    return subsets


def choose_lstm(summary: pd.DataFrame, seeds: list[int]):
    # Validation loss breaks accuracy ties; candidate order breaks any remaining tie.
    candidates = [name for name in CONFIGS if name.startswith("lstm_")]
    eligible = summary[summary.config_id.isin(candidates) & (summary.n_runs == len(seeds))]
    if eligible.empty:
        return None
    order = {name: index for index, name in enumerate(candidates)}
    ranked = eligible.assign(tie_order=eligible.config_id.map(order)).sort_values(
        ["best_val_accuracy_mean", "best_val_loss_mean", "tie_order"], ascending=[False, True, True])
    return str(ranked.iloc[0].config_id)


def canonical_comparison(runs, selected_lstm: str | None, test: pd.DataFrame,
                         results_dir: Path, output: Path, subsets, publish: bool):
    canonical = {}
    for model in ["nb", "lr"]:
        path = results_dir / f"preds_{model}.csv"
        if path.is_file():
            canonical[model] = read_predictions(path, test)
    for name, config in [("rnn", "rnn_h128_d0"), ("lstm", selected_lstm)]:
        if config is not None and (config, 42) in runs:
            canonical[name] = runs[(config, 42)]["predictions"]
    rows = []
    for name, prediction in canonical.items():
        correct = (prediction.pred == test.label).to_numpy()
        row = {"model": name, "seed": 42 if name in {"rnn", "lstm"} else None,
               "config_id": selected_lstm if name == "lstm" else "rnn_h128_d0" if name == "rnn" else "tfidf_unigram_bigram"}
        for subset in ["all", "negation", "no_negation"]:
            mask = subsets[subset]
            row[f"{subset}_n"] = int(mask.sum())
            row[f"{subset}_accuracy"] = float(correct[mask].mean()) if mask.any() else np.nan
        rows.append(row)
    comparison = pd.DataFrame(rows)
    comparison.to_csv(output / "canonical_comparison.csv", index=False)
    if publish:
        if not {"rnn", "lstm"}.issubset(canonical):
            raise ValueError("Cannot publish: canonical seed-42 RNN/LSTM predictions are missing")
        results_dir.mkdir(parents=True, exist_ok=True)
        for name in ["rnn", "lstm"]:
            canonical[name][["text", "label", "pred"]].to_csv(results_dir / f"preds_{name}.csv", index=False)
    examples = pd.DataFrame({"row_id": np.arange(len(test)), "text": test.text,
                             "label": test.label, "has_negation": subsets["negation"]})
    for name, prediction in canonical.items():
        examples[f"pred_{name}"] = prediction.pred
        if "prob_positive" in prediction:
            examples[f"prob_{name}"] = prediction.prob_positive
    case_rows = []
    if "lstm" in canonical:
        lstm_ok = canonical["lstm"].pred.eq(test.label).to_numpy()
        baselines = [name for name in ["nb", "lr"] if name in canonical]
        if baselines:
            all_base_wrong = np.logical_and.reduce([
                canonical[name].pred.ne(test.label).to_numpy() for name in baselines])
            all_base_right = np.logical_and.reduce([
                canonical[name].pred.eq(test.label).to_numpy() for name in baselines])
            categories = {
                "lstm_right_both_baselines_wrong": lstm_ok & all_base_wrong,
                "lstm_wrong_both_baselines_right": ~lstm_ok & all_base_right,
                "lstm_and_both_baselines_wrong": ~lstm_ok & all_base_wrong,
            }
        else:
            categories = {"lstm_wrong": ~lstm_ok}
        for category, mask in categories.items():
            for is_negation in [True, False]:
                subset = examples[mask & (subsets["negation"] == is_negation)].copy()
                # First rows in original test order, never selected by confidence.
                subset = subset.head(3)
                subset.insert(0, "category", category)
                case_rows.append(subset)
    cases = pd.concat(case_rows, ignore_index=True) if case_rows else examples.iloc[:0].copy()
    cases.to_csv(output / "error_cases.csv", index=False)
    return comparison, cases


def plot_canonical(comparison, figures: Path):
    if comparison.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(comparison))
    for offset, group, label, color in [(-0.19, "no_negation", "Without negation", "#5384B4"),
                                        (0.19, "negation", "With negation", "#D78B45")]:
        ax.bar(x + offset, comparison[f"{group}_accuracy"] * 100, 0.36, label=label, color=color)
    ax.set(xticks=x, xticklabels=comparison.model.str.upper(), ylim=(0, 100),
           ylabel="Test accuracy (%)", title="Canonical predictions: neural models use fixed seed 42")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    save_figure(fig, figures, "canonical_negation_comparison")


def fmt_accuracy(mean, std):
    suffix = f" ± {100 * std:.2f}" if pd.notna(std) else " (one run)"
    return f"{100 * mean:.2f}{suffix}"


def diagnostic_sections(output: Path) -> str:
    sections = []
    directory = output / "diagnostics"
    temporal = directory / "temporal_gradient_summary.csv"
    if temporal.is_file():
        seed_summary = directory / "temporal_gradient_seed_summary.csv"
        if seed_summary.is_file():
            seed_frame = pd.read_csv(seed_summary)
            frame = seed_frame.groupby(["state", "config_id", "distance_to_end"], sort=False).agg(
                n_seeds=("seed", "nunique"), n_sentences=("n_sentences", "first"),
                median=("median", "median"), seed_min=("median", "min"),
                seed_max=("median", "max")).reset_index()
            aggregation_note = "Each seed first contributes its median across sentences; the table shows the median and min–max range of those seed medians. The figure uses the same aggregation and includes the number of contributing sentences at every distance."
        else:
            frame = pd.read_csv(temporal)
            aggregation_note = "The table is the pooled descriptive distribution over sentence–seed observations; those observations are not independent training repetitions."
        protocol_path = directory / "temporal_probe_protocol.json"
        protocol = json.loads(protocol_path.read_text()) if protocol_path.is_file() else {}
        distances = {0, 5, 10, 20, 30, 50, 100}
        if not frame.empty:
            distances.add(int(frame.distance_to_end.max()))
        selected = frame[frame.distance_to_end.isin(distances)].copy()
        for field in ["median", "q25", "q75", "seed_min", "seed_max"]:
            if field in selected:
                selected[field] = selected[field].map(lambda value: f"{value:.3g}")
        lengths = protocol.get("sample_lengths", [])
        sample_note = (f"The probe uses {len(protocol.get('sample_ids', []))} fixed validation examples "
                       f"with whitespace-token lengths {min(lengths)}–{max(lengths)}, "
                       f"across seeds {protocol.get('seeds', [])}. " if lengths else "")
        maximum_error = protocol.get("forward_max_absolute_error")
        error_note = (f"The maximum absolute forward-equivalence error between the probe and "
                      f"the trained encoder is `{maximum_error}`. " if maximum_error is not None else "")
        precision_note = ""
        if protocol.get("probe_dtype"):
            precision_note = (f"This diagnostic evaluates the saved checkpoint weights on "
                              f"`{protocol.get('probe_device', 'recorded device')}` in "
                              f"`{protocol['probe_dtype']}` for numerical stability. "
                              "The training and test-prediction results retain their original recorded precision; inference timing is measured separately. ")
        sections.append("## Time-step gradient diagnostic\n\n" + sample_note + error_note + precision_note
                        + "Examples are chosen from long, untruncated validation sentences, so this is a targeted diagnostic rather than an estimate for the full test distribution. "
                        + aggregation_note
                        + " The shared normalization and support rule are recorded in `diagnostics/temporal_probe_protocol.json`. Seed ranges are descriptive, not confidence intervals.\n\n"
                        + markdown_table(selected)
                        + "\n\nSelected distances are shown above; all distances remain in `diagnostics/temporal_gradient_summary.csv`. See `figures/temporal_gradients.png` and `.pdf`. Gradient ratios describe these trained models and examples; they do not establish a universal ordering between architectures.")
    benchmark = directory / "inference_benchmark.csv"
    if benchmark.is_file():
        frame = pd.read_csv(benchmark)
        protocol_path = directory / "inference_benchmark_protocol.json"
        protocol = json.loads(protocol_path.read_text()) if protocol_path.is_file() else {}
        columns = [field for field in ["config_id", "seed", "batch_size", "median_ms",
                                      "q25_ms", "q75_ms", "sentences_per_second", "device",
                                      "dtype", "num_threads"] if field in frame]
        table = frame[columns].copy()
        for field in ["median_ms", "q25_ms", "q75_ms", "sentences_per_second"]:
            if field in table:
                table[field] = table[field].map(lambda value: f"{value:.3f}")
        scope = protocol.get("scope", "See the benchmark protocol for timing scope.")
        excluded = protocol.get("excluded", "See the benchmark protocol for excluded work.")
        sections.append("## Measured inference efficiency\n\n" + markdown_table(table)
                        + f"\n\nTiming scope: {scope}\n\nExcluded: {excluded}\n\n"
                        + "Times use the same machine, fixed input batches and predeclared seed, with warm-up and repeated measurements. GPU work is synchronized. These are implementation-specific timings, not matched-FLOPs or matched-time training experiments. Single-sentence latency and batched throughput answer different deployment questions. Complete inputs, hardware, warm-up and repeat settings are in `diagnostics/inference_benchmark_protocol.json`.")
    return "\n\n".join(sections)


def write_handoff(output: Path, runs_frame, summary, parameters, comparison, cases,
                  selected_lstm, seeds, missing, test, publish, has_gradients):
    table_rows = []
    for row in summary.itertuples(index=False):
        table_rows.append({"Configuration": LABELS[row.config_id], "Seeds": row.n_runs,
                           "Validation accuracy (%)": fmt_accuracy(row.best_val_accuracy_mean, row.best_val_accuracy_std),
                           "Test accuracy (%)": fmt_accuracy(row.test_accuracy_mean, row.test_accuracy_std),
                           "Negation accuracy (%)": fmt_accuracy(row.test_negation_accuracy_mean, row.test_negation_accuracy_std),
                           "Mean training seconds": f"{row.train_seconds_mean:.1f}"})
    neg_n = int(test.text.map(lambda text: bool(NEGATION.search(text))).sum())
    completeness = (f"**PARTIAL REPORT: {len(runs_frame)}/{len(CONFIGS) * len(seeds)} required runs. "
                    "Team prediction files have not been published.**\n\nMissing: "
                    + ", ".join(f"{config}/seed={seed}" for config, seed in missing)) if missing else (
                        f"Complete experiment: {len(runs_frame)} runs ({len(CONFIGS)} configurations × {len(seeds)} seeds).")
    canonical_table = comparison.copy()
    for field in ["all_accuracy", "negation_accuracy", "no_negation_accuracy"]:
        if field in canonical_table:
            canonical_table[field] = canonical_table[field].map(lambda value: f"{100 * value:.2f}%")
    selected = f"`{selected_lstm}`" if selected_lstm else "Not available: no complete LSTM configuration"
    findings = []
    indexed = summary.set_index("config_id")
    if all(name in indexed.index for name in CONFIGS[:2]):
        delta = 100 * (indexed.loc["lstm_h128_d0", "test_accuracy_mean"]
                       - indexed.loc["rnn_h128_d0", "test_accuracy_mean"])
        findings.append(f"At hidden size 128 and dropout 0, LSTM minus RNN mean test accuracy is {delta:+.2f} percentage points.")
    if all(name in indexed.index for name in ["lstm_h128_d0", "rnn_h304_d0"]):
        delta = 100 * (indexed.loc["lstm_h128_d0", "test_accuracy_mean"]
                       - indexed.loc["rnn_h304_d0", "test_accuracy_mean"])
        findings.append(f"For approximately matched non-embedding parameters, LSTM h=128 minus RNN h=304 is {delta:+.2f} percentage points.")
    if selected_lstm is not None and "lstm_h128_d0" in indexed.index:
        delta = 100 * (indexed.loc[selected_lstm, "test_accuracy_mean"]
                       - indexed.loc["lstm_h128_d0", "test_accuracy_mean"])
        findings.append(f"The validation-selected dropout configuration is {selected}; its mean test accuracy differs from dropout 0 by {delta:+.2f} percentage points. Selection used validation accuracy only.")
    experiment_path = output / "experiment.json"
    experiment = json.loads(experiment_path.read_text()) if experiment_path.is_file() else None
    report = f"""# B handoff: RNN/LSTM sentiment experiments

{completeness}

## Question and experimental protocol

We study sentence-level binary sentiment classification using the shared SST-2 CSV splits. Labels are 0 (negative) and 1 (positive). Train/validation/test membership and original test row order are unchanged. Vocabulary is fitted on training text only; embeddings are learned from scratch. The same-width comparison uses a single-layer, unidirectional RNN or LSTM with embedding dimension 128, hidden size 128, and dropout 0. The parameter-matched comparison increases the RNN hidden size to 304. The LSTM dropout ablation uses 0, 0.2, and 0.5, applied to the sentence representation before the classifier.

The fixed seeds are {', '.join(map(str, seeds))}. Each run chooses its checkpoint by validation accuracy under the documented validation tie rule. Test scores are reporting outcomes, not selection criteria. `experiment.json` and each run's `config.json` record the effective training settings, environment, and dataset provenance. Training/validation learning-curve metrics are evaluated with dropout disabled. Early stopping means runs can use different numbers of epochs; `runs.csv` records the realized cost.

## Results across random seeds

{markdown_table(pd.DataFrame(table_rows))}

Values after ± are sample standard deviations across training seeds, not confidence intervals and not test-sample uncertainty. These are descriptive comparisons; small differences should be interpreted alongside seed variation.

{chr(10).join('- ' + finding for finding in findings)}

## Parameter accounting

{markdown_table(parameters)}

Embedding, recurrent, and classifier parameters are listed separately. Matching shared embedding totals alone could hide a substantial recurrent-parameter difference. Parameter matching changes representation width, so the same-width and parameter-matched comparisons should be discussed together.

## Main model selection and shared prediction files

The main LSTM configuration is {selected}, selected by mean best validation accuracy across the required seeds. Accuracy ties use lower mean validation loss, followed by lower dropout in the predeclared configuration order. The shared `preds_lstm.csv` uses this configuration's fixed seed 42, and `preds_rnn.csv` uses RNN h=128, dropout 0, seed 42. Seed 42 was specified in advance and is not chosen by test performance. The architectural comparison above continues to compare the dropout-0 LSTM against both RNN widths; the dropout-selected LSTM is a separate final-model result.

Shared prediction publication: **{'completed' if publish else 'disabled; files were not changed'}**. The exact seed-specific comparison below is for qualitative analysis and the team's existing analysis script; it is separate from the multi-seed averages above.

{markdown_table(canonical_table) if not canonical_table.empty else 'No canonical comparison is available.'}

## Negation and sentence-length analysis

The existing team negation regex is reused unchanged: `{NEGATION.pattern}` (case-insensitive). It identifies {neg_n} of {len(test)} test sentences; {len(test) - neg_n} have no matching negation token. This lexical subset does not establish the semantic scope of a negation or prove that a model understands negation. The TF-IDF NB/LR baselines use **unigrams and bigrams**, and can already encode local phrases such as “not good.”

`subgroup_runs.csv` and `subgroup_summary.csv` contain all/negation/non-negation accuracy and whitespace-token length groups 1–10, 11–20, 21–30, 31–50, and 51+. Length is measured before truncation. Small groups should be interpreted cautiously.

## Gradient evidence and its limits

{'`figures/training_gradients.png` shows gradient norms before clipping and recurrent-gradient RMS. Rolling-median smoothing uses 31 steps; shaded bands are ±1 sample SD across seeds on shared steps.' if has_gradients else 'Training-gradient logs were unavailable; the gradient figure has not been generated.'}

A smaller global parameter-gradient norm is not direct evidence of vanishing gradients through time: it also depends on convergence, batch content, loss scaling, and parameterization. Recurrent RMS reduces the direct dependence on the number of recurrent parameters, but does not remove those other effects. A time-step gradient probe, if present, is a separate diagnostic using fixed validation examples; it must document the sampled states, distance convention, and normalization. It is not evidence that LSTM must always retain distant information or outperform RNN.

An LSTM hidden-state (`h_t`) gradient does not include every path that propagates directly along cell states (`c_t`). Faster decay of the sampled hidden-state gradient therefore cannot by itself establish that the LSTM has worse overall gradient propagation or memory. Interpret the hidden-state and cell-state panels separately; their within-state normalized ratios do not make hidden and cell coordinates interchangeable.

For learning curves, faint lines show individual seeds. Means and ±1 SD bands use only epochs observed for every seed in a configuration; no stopped run is extrapolated.

{diagnostic_sections(output)}

## Cases for discussion

`error_cases.csv` includes both LSTM successes and failures relative to the baselines, with negation and non-negation cases separated. Each category takes the first three cases in original test order, rather than selecting unusually confident examples. Predictions are model outputs, not human explanations of the decision.

{markdown_table(cases[[c for c in ['category', 'row_id', 'text', 'label', 'has_negation', 'pred_nb', 'pred_lr', 'pred_rnn', 'pred_lstm'] if c in cases]].head(9)) if not cases.empty else 'No case table is available.'}

## Files to give C

- `summary.csv`: configuration-level mean and sample SD across seeds.
- `runs.csv`: one row per training run, including validation choice and realized cost.
- `parameters.csv`: embedding/recurrent/classifier/total parameter accounting.
- `canonical_comparison.csv`: NB/LR plus fixed-seed RNN and selected LSTM scores.
- `subgroup_runs.csv`, `subgroup_summary.csv`: negation and sentence-length results with sample counts.
- `error_cases.csv`: paired predictions and representative success/failure cases.
- `figures/*.png` and `figures/*.pdf`: raster and vector report figures.
- `runs/*/history.csv`, `gradients.csv`, `metrics.json`, `config.json`, `predictions.csv`: auditable raw outputs.
- `runs/*/checkpoint.pt`, `experiment.json`, and the source/README: reproducibility artifacts.

## Suggested report claims

Use the observed differences above to state whether an advantage is clear, small, or unstable across seeds. Keep same-width, matched-parameter, and dropout questions separate. Overfitting should be discussed from training/validation trajectories rather than test-set tuning. Report a weak or absent LSTM advantage if that is what the results show. Training time is specific to the recorded machine and implementation; it is not a FLOPs-matched comparison.
"""
    if experiment is None:
        report += "\n**Provenance limitation:** `experiment.json` is missing; consult individual run configs before claiming full reproducibility.\n"
    (output / "HANDOFF_TO_C.md").write_text(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "b")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--allow-incomplete", action="store_true")
    parser.add_argument("--no-publish", action="store_true", help="Do not write shared preds_rnn/lstm.csv")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds must be unique")
    output = args.output_dir.resolve()
    test = pd.read_csv(args.data_dir / "test.csv", keep_default_na=False)
    if not {"text", "label"}.issubset(test):
        raise SystemExit("Test CSV must have text,label columns")
    test["label"] = pd.to_numeric(test.label, errors="raise")
    if not test.label.isin([0, 1]).all():
        raise SystemExit("Test labels must contain only 0/1")
    test["label"] = test.label.astype(int)
    runs, missing = load_runs(output, args.seeds, test, args.allow_incomplete)
    protocol = next(iter(runs.values()))["config"]
    for split in ["train", "validation", "test"]:
        path = args.data_dir / f"{split}.csv"
        if path.is_file():
            actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()
            if protocol["data_sha256"].get(split) != actual_hash:
                raise SystemExit(f"{path}: supplied data differs from the recorded {split} dataset")
    output.mkdir(parents=True, exist_ok=True)
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    runs_frame, summary, parameters = summarize_runs(runs, output)
    subsets = subgroup_results(runs, test, output)
    selected_lstm = choose_lstm(summary, args.seeds)
    publish = not args.no_publish and not missing and 42 in args.seeds
    comparison, cases = canonical_comparison(runs, selected_lstm, test, args.results_dir, output, subsets, publish)
    plot_history(runs, CONFIGS[:2], figures, "rnn_lstm_learning_curves")
    plot_history(runs, [CONFIGS[1], CONFIGS[3], CONFIGS[4]], figures, "dropout_learning_curves")
    has_gradients = plot_gradients(runs, figures)
    plot_accuracy(summary, CONFIGS[:3], figures, "architecture_comparison",
                  "Same-width and approximately parameter-matched comparisons")
    plot_accuracy(summary, [CONFIGS[1], CONFIGS[3], CONFIGS[4]], figures, "dropout_accuracy",
                  "LSTM dropout ablation")
    plot_canonical(comparison, figures)
    selection = {"complete": not missing, "seeds": args.seeds,
                 "selected_lstm_config": selected_lstm,
                 "selection_metric": "mean best validation accuracy across required seeds",
                 "tie_rule": "lower mean validation loss, then lower dropout in the predeclared order",
                 "canonical_seed": 42, "canonical_rnn_config": "rnn_h128_d0",
                 "published_shared_predictions": publish,
                 "missing_runs": [{"config_id": name, "seed": seed} for name, seed in missing]}
    (output / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    write_handoff(output, runs_frame, summary, parameters, comparison, cases,
                  selected_lstm, args.seeds, missing, test, publish, has_gradients)
    print(f"Summarized {len(runs)} runs; selected LSTM: {selected_lstm}; shared predictions published: {publish}", flush=True)
    if missing:
        print(f"PARTIAL REPORT: {len(missing)} runs are missing; see selection.json.", flush=True)
    print(f"C handoff: {output / 'HANDOFF_TO_C.md'}", flush=True)


if __name__ == "__main__":
    main()
