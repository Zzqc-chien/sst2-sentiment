"""Audit and summarize the fixed-15-epoch, validation-selected staged study.

    python src/summarize_staged.py --output-dir results/b_fixed15

Stage membership and decisions come from stages.json; architecture definitions
come from configs.json.  This script never changes the previous study or the
team's root prediction files.  --allow-incomplete permits a partial evaluated
report after selection is frozen; it may read test data for prediction audits.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from .error_analysis import NEGATION
    from .summarize_neural import diagnostic_sections, markdown_table, read_predictions, save_figure
except ImportError:
    from error_analysis import NEGATION
    from summarize_neural import diagnostic_sections, markdown_table, read_predictions, save_figure


ROOT = Path(__file__).resolve().parent.parent
PARAMETERS = ["embedding_params", "recurrent_params", "classifier_params",
              "non_embedding_params", "total_params"]
VAL_METRICS = ["final_val_accuracy", "final_val_loss", "best_val_accuracy",
               "best_val_loss", "best_epoch", "train_seconds", "epoch_seconds_median"]
TEST_METRICS = ["test_accuracy", "test_loss", "test_negation_accuracy", "test_no_negation_accuracy",
                "best_checkpoint_test_accuracy", "best_checkpoint_test_loss",
                "best_checkpoint_test_negation_accuracy", "best_checkpoint_test_no_negation_accuracy"]
WEIGHT_METRICS = ["final_weight_l1_sum", "final_weight_l2_squared_sum",
                  "final_near_zero_fraction_abs_lt_1e_3", "final_regularization_penalty"]
COMMON_FIELDS = [
    "schema_version", "embedding_dim", "max_length", "vocab_min_freq", "max_vocab",
    "vocab_size", "vocab_sha256", "batch_size", "optimizer", "learning_rate", "optimizer_weight_decay",
    "clip_grad_norm", "max_epochs", "num_layers", "bidirectional", "smoke",
    "data_sha256", "effective_rows", "device", "num_threads", "code_sha256",
    "early_stopping", "primary_endpoint", "regularization_scope",
]
MODEL_FIELDS = ["kind", "hidden_size", "dropout", "regularization", "reg_lambda"]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def label(config):
    regularizer = str(config.get("regularization", "none"))
    base = f"{str(config['kind']).upper()} h={config['hidden_size']}, p={config['dropout']:g}"
    return base if regularizer == "none" else f"{base}, {regularizer.upper()} λ={config['reg_lambda']:g}"


def read_manifest(path: Path, config_path: Path):
    manifest = json.loads(path.read_text())
    definitions = json.loads(config_path.read_text())
    if "configurations" in definitions:
        definitions = definitions["configurations"]
    if manifest.get("primary_endpoint") != "final_epoch" or manifest.get("epochs") != 15:
        raise ValueError("This report requires a declared final-epoch endpoint and exactly 15 epochs")
    seeds = manifest.get("seeds")
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Manifest seeds must be a nonempty unique list")
    stages = manifest.get("stages", [])
    if not stages or len({stage["id"] for stage in stages}) != len(stages):
        raise ValueError("Manifest must declare stages with unique ids")
    for stage in stages:
        if not stage.get("config_ids") or len(set(stage["config_ids"])) != len(stage["config_ids"]):
            raise ValueError(f"{stage['id']}: empty or duplicate configuration ids")
        for name in stage["config_ids"]:
            if name not in definitions:
                raise ValueError(f"{stage['id']}: {name} is not in configs.json")
    confirmation = manifest.get("confirmation", {})
    if confirmation.get("selection_uses_confirmation") is not False and confirmation:
        raise ValueError("Confirmation must explicitly be excluded from model selection")
    if set(confirmation.get("seeds", [])) & set(seeds):
        raise ValueError("Confirmation seeds overlap selection seeds")
    for name in confirmation.get("config_ids", []):
        if name not in definitions:
            raise ValueError(f"Unknown confirmation configuration {name}")
    return manifest, definitions


def validate_run(directory: Path, config_id, seed, definition, test, epochs, allow_incomplete):
    metrics_path = directory / "metrics.json"
    if not metrics_path.is_file():
        metrics_path = directory / "training_metrics.json"
    if not metrics_path.is_file():
        return None
    metric = json.loads(metrics_path.read_text())
    if metric.get("complete") is not True or metric.get("training_complete") is not True:
        raise ValueError(f"{metrics_path}: training completion is not explicit")
    config = json.loads((directory / "config.json").read_text())
    if (config.get("config_id"), config.get("seed")) != (config_id, seed):
        raise ValueError(f"{directory}: run identity mismatch")
    if (metric.get("config_id"), metric.get("seed")) != (config_id, seed):
        raise ValueError(f"{metrics_path}: metric identity mismatch")
    if config.get("smoke") is not False or config.get("early_stopping") is not False:
        raise ValueError(f"{directory}: formal fixed-epoch runs cannot use smoke mode or early stopping")
    if config.get("primary_endpoint") != "final_epoch" or config.get("max_epochs") != epochs:
        raise ValueError(f"{directory}: endpoint or epoch budget does not match the manifest")
    if config.get("optimizer_weight_decay") != 0:
        raise ValueError(f"{directory}: this study uses explicit penalties and Adam with zero weight decay")
    for field in MODEL_FIELDS:
        expected = definition.get(field, "none" if field == "regularization" else 0.0 if field == "reg_lambda" else None)
        if config.get(field) != expected:
            raise ValueError(f"{directory}: {field} disagrees with configs.json")
    if config.get("embedding_dim") != 128 or config.get("num_layers") != 1 or config.get("bidirectional") is not False:
        raise ValueError(f"{directory}: expected embedding=128 and a single unidirectional recurrent layer")
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    if metric.get("config_fingerprint") != fingerprint:
        raise ValueError(f"{directory}: config fingerprint mismatch")
    if any(field not in config for field in COMMON_FIELDS):
        raise ValueError(f"{directory}: missing shared-protocol provenance")
    if metric.get("train_sha256") != config["data_sha256"].get("train"):
        raise ValueError(f"{directory}: training-data provenance mismatch")
    if metric.get("primary_endpoint") != "final_epoch" or metric.get("final_epoch") != epochs:
        raise ValueError(f"{directory}: metric endpoint must be final epoch {epochs}")
    for field in VAL_METRICS + PARAMETERS + ["epochs_trained", "optimizer_steps"]:
        if field not in metric or not np.isfinite(float(metric[field])):
            raise ValueError(f"{metrics_path}: missing or nonfinite {field}")
    history = pd.read_csv(directory / "history.csv")
    required_history = {"epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy"}
    if not required_history.issubset(history) or not np.array_equal(history.epoch, np.arange(1, epochs + 1)):
        raise ValueError(f"{directory}: learning history must contain exactly epochs 1–{epochs}")
    if not np.isfinite(history[list(required_history)].to_numpy()).all():
        raise ValueError(f"{directory}: nonfinite history values")
    gradients = pd.read_csv(directory / "gradients.csv")
    expected_steps = math.ceil(config["effective_rows"]["train"] / config["batch_size"]) * epochs
    if not {"step", "epoch"}.issubset(gradients) or not np.array_equal(gradients.step, np.arange(1, expected_steps + 1)):
        raise ValueError(f"{directory}: expected exactly {expected_steps} ordered optimizer-step gradient records")
    per_epoch = math.ceil(config["effective_rows"]["train"] / config["batch_size"])
    if not np.array_equal(gradients.epoch, np.repeat(np.arange(1, epochs + 1), per_epoch)):
        raise ValueError(f"{directory}: unequal or missing updates per epoch")
    if metric["optimizer_steps"] != expected_steps or metric["epochs_trained"] != epochs:
        raise ValueError(f"{directory}: metrics disagree with the fixed update budget")
    if config["effective_rows"]["train"] == 6920 and config["batch_size"] == 64 and expected_steps != 1635:
        raise ValueError(f"{directory}: the agreed study requires 1,635 updates")
    if metric.get("test_evaluated") is True and metric.get("test_rows") != len(test):
        raise ValueError(f"{directory}: test-row count mismatch")
    for field, column in [("final_val_accuracy", "val_accuracy"), ("final_val_loss", "val_loss")]:
        if not np.isclose(metric[field], history.iloc[-1][column], atol=1e-8):
            raise ValueError(f"{directory}: {field} is not the final history endpoint")
    best = history.sort_values(["val_accuracy", "val_loss", "epoch"], ascending=[False, True, True]).iloc[0]
    if (metric["best_epoch"] != best.epoch or not np.isclose(metric["best_val_accuracy"], best.val_accuracy, atol=1e-8)
            or not np.isclose(metric["best_val_loss"], best.val_loss, atol=1e-8)):
        raise ValueError(f"{directory}: best-checkpoint metadata disagrees with validation history")
    evaluated = metric.get("test_evaluated") is True
    if not evaluated and not allow_incomplete:
        raise ValueError(f"{directory}: test evaluation is deferred; use --allow-incomplete for a partial report")
    predictions = None
    best_predictions = None
    if evaluated:
        for field in TEST_METRICS:
            if field not in metric or not np.isfinite(float(metric[field])):
                raise ValueError(f"{metrics_path}: missing or nonfinite {field}")
        predictions = read_predictions(directory / "predictions.csv", test)
        final_predictions = read_predictions(directory / "predictions_final.csv", test)
        best_predictions = read_predictions(directory / "predictions_best.csv", test)
        if not predictions.pred.equals(final_predictions.pred):
            raise ValueError(f"{directory}: primary predictions are not final-epoch predictions")
        negation = test.text.map(lambda text: bool(NEGATION.search(text))).to_numpy()
        for prediction, prefix in [(predictions, ""), (best_predictions, "best_checkpoint_")]:
            correct = prediction.pred.eq(test.label).to_numpy()
            for suffix, mask in [("accuracy", np.ones(len(test), dtype=bool)),
                                 ("negation_accuracy", negation), ("no_negation_accuracy", ~negation)]:
                if mask.any() and not np.isclose(metric[prefix + "test_" + suffix], correct[mask].mean(), atol=1e-8):
                    raise ValueError(f"{directory}: {prefix}test_{suffix} does not match predictions")
        for suffix in ["accuracy", "loss", "negation_accuracy", "no_negation_accuracy"]:
            if not np.isclose(metric["test_" + suffix], metric["final_checkpoint_test_" + suffix], atol=1e-8):
                raise ValueError(f"{directory}: main and final-checkpoint test metrics differ")
    metric.update({"run_dir": str(directory.resolve()), "test_evaluated": evaluated,
                   **{field: config[field] for field in MODEL_FIELDS}})
    return {"metrics": metric, "config": config, "history": history, "gradients": gradients,
            "predictions": predictions, "best_predictions": best_predictions, "path": directory}


def load_runs(output, manifest, definitions, test, allow_incomplete):
    names = list(dict.fromkeys(name for stage in manifest["stages"] for name in stage["config_ids"]))
    expected = [(name, seed) for name in names for seed in manifest["seeds"]]
    confirmation = manifest.get("confirmation", {})
    expected += [(name, seed) for name in confirmation.get("config_ids", []) for seed in confirmation.get("seeds", [])]
    runs, missing = {}, []
    common = None
    embeddings = {}
    for name, seed in expected:
        directory = output / "runs" / f"{name}_seed{seed}"
        run = validate_run(directory, name, seed, definitions[name], test, manifest["epochs"], allow_incomplete)
        if run is None:
            missing.append((name, seed))
            continue
        candidate = {field: run["config"][field] for field in COMMON_FIELDS}
        if common is None:
            common = candidate
        elif candidate != common:
            changed = [field for field in COMMON_FIELDS if candidate[field] != common[field]]
            raise ValueError(f"{directory}: mixed shared protocols: {', '.join(changed)}")
        embedding = run["metrics"].get("initial_embedding_sha256")
        if not embedding or (seed in embeddings and embeddings[seed] != embedding):
            raise ValueError(f"{directory}: initial embeddings differ across configurations for seed {seed}")
        embeddings[seed] = embedding
        runs[(name, seed)] = run
        if not run["metrics"]["test_evaluated"]:
            missing.append((name, seed))
    if missing and not allow_incomplete:
        raise SystemExit(f"Incomplete staged experiment: {len(missing)} missing/unevaluated runs: {missing}")
    if not runs:
        raise SystemExit(f"No trained staged runs found under {output / 'runs'}")
    return runs, missing, common


def summarize(runs, seeds, definitions):
    rows = [run["metrics"] for (name, seed), run in runs.items() if seed in seeds]
    frame = pd.DataFrame(rows)
    metrics = [field for field in VAL_METRICS + TEST_METRICS + WEIGHT_METRICS if field in frame]
    grouped = frame.groupby("config_id", sort=False)
    stats = grouped[metrics].agg(["mean", "std"])
    stats.columns = [f"{field}_{stat}" for field, stat in stats.columns]
    stats.insert(0, "n_runs", grouped.size())
    stats.insert(1, "n_test_evaluated", grouped.test_evaluated.sum())
    stats = stats.reset_index()
    for name, group in grouped:
        if any(group[field].nunique() != 1 for field in PARAMETERS):
            raise ValueError(f"{name}: parameter counts differ across seeds")
    parameters = grouped[PARAMETERS].first().reset_index()
    stats = stats.merge(parameters, on="config_id", validate="one_to_one")
    metadata = pd.DataFrame([{"config_id": name, **{field: definitions[name].get(field) for field in MODEL_FIELDS}}
                             for name in frame.config_id.unique()])
    stats = stats.merge(metadata, on="config_id", validate="one_to_one")
    return frame, stats, parameters


def select(summary, candidates, required_seeds):
    selected = summary[summary.config_id.isin(candidates) & (summary.n_runs == required_seeds)].copy()
    if len(selected) != len(candidates):
        return None
    selected = selected.assign(validation_accuracy_rank=selected.final_val_accuracy_mean.round(12))
    selected = selected.sort_values(["validation_accuracy_rank", "final_val_loss_mean", "non_embedding_params", "config_id"],
                                    ascending=[False, True, True, True])
    return str(selected.iloc[0].config_id)


def audit_decisions(manifest, definitions, summary):
    rows = []
    decisions = manifest.get("decisions", {})
    for index, stage in enumerate(manifest["stages"]):
        if index == 1:
            selected_dropout = decisions.get("dropout", {}).get("selected_dropout")
            if selected_dropout is None or any(definitions[name]["dropout"] != selected_dropout for name in stage["config_ids"]):
                raise ValueError("Width-stage dropout must equal the preceding validation-selected dropout")
        if index == 2:
            size_choice = decisions.get("size", {}).get("selected_config_id")
            if size_choice not in definitions:
                raise ValueError("Regularization stage needs the preceding validation-selected width")
            expected = definitions[size_choice]
            if any((definitions[name]["hidden_size"], definitions[name]["dropout"]) !=
                   (expected["hidden_size"], expected["dropout"]) for name in stage["config_ids"]):
                raise ValueError("Regularization candidates must share the selected width and dropout")
            if size_choice not in stage["config_ids"]:
                raise ValueError("Regularization stage must include its unchanged no-penalty size control")
    mapping = {"stage1": "dropout", "stage2": "size", "stage3": "regularization"}
    for index, stage in enumerate(manifest["stages"]):
        decision_key = mapping.get(stage["id"], ["dropout", "size", "regularization"][min(index, 2)])
        candidates = stage["config_ids"]
        if decision_key == "dropout":
            candidates = [name for name in candidates if definitions[name]["kind"] == "lstm"]
        chosen = select(summary, candidates, len(manifest["seeds"]))
        declared = decisions.get(decision_key, {}).get("selected_config_id")
        if declared is not None and chosen is not None and declared != chosen:
            raise ValueError(f"{decision_key}: manifest selected {declared}, but validation rule selects {chosen}")
        logged = decisions.get(decision_key, {}).get("validation_candidates", [])
        if logged and chosen is not None:
            if {row["config_id"] for row in logged} != set(candidates):
                raise ValueError(f"{decision_key}: logged candidate set disagrees with the declared stage")
            indexed = summary.set_index("config_id")
            for row in logged:
                name = row["config_id"]
                for logged_field, field in [("mean_final_val_accuracy", "final_val_accuracy_mean"),
                                            ("mean_final_val_loss", "final_val_loss_mean")]:
                    if logged_field in row and not np.isclose(row[logged_field], indexed.loc[name, field], rtol=0, atol=1e-12):
                        raise ValueError(f"{decision_key}: logged {logged_field} does not match saved runs for {name}")
        subset = summary[summary.config_id.isin(candidates)].copy()
        subset = subset.assign(validation_accuracy_rank=subset.final_val_accuracy_mean.round(12)).sort_values(
            ["validation_accuracy_rank", "final_val_loss_mean", "non_embedding_params", "config_id"],
            ascending=[False, True, True, True])
        for rank, row in enumerate(subset.itertuples(index=False), 1):
            rows.append({"stage_id": stage["id"], "decision": decision_key, "config_id": row.config_id,
                         "validation_rank": rank, "selected": row.config_id == chosen,
                         "declared_selected": row.config_id == declared,
                         "final_val_accuracy_mean": row.final_val_accuracy_mean,
                         "final_val_loss_mean": row.final_val_loss_mean,
                         "non_embedding_params": row.non_embedding_params})
    return pd.DataFrame(rows)


def learning_curves(runs, names, seeds, definitions, figures, stem, title):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fields = [("train_loss", "Train BCE (eval mode)"), ("val_loss", "Validation BCE"),
              ("train_accuracy", "Train accuracy (eval mode)"), ("val_accuracy", "Validation accuracy")]
    for color_index, name in enumerate(names):
        histories = [run["history"].set_index("epoch") for (config, seed), run in runs.items()
                     if config == name and seed in seeds]
        if not histories:
            continue
        color = plt.get_cmap("tab10")(color_index % 10)
        for ax, (field, ylabel) in zip(axes.flat, fields):
            for history in histories:
                ax.plot(history.index, history[field], alpha=0.11, color=color, linewidth=0.7)
            values = pd.concat([frame[field] for frame in histories], axis=1)
            mean, std = values.mean(axis=1), values.std(axis=1, ddof=1).fillna(0)
            ax.plot(mean.index, mean, color=color, label=label(definitions[name]))
            if len(histories) > 1:
                ax.fill_between(mean.index, mean - std, mean + std, color=color, alpha=0.11)
            ax.set(xlabel="Epoch", ylabel=ylabel, title=ylabel, xticks=[1, 5, 10, 15])
            ax.grid(alpha=0.2)
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(title + "\nAll runs: 15 epochs; shading = ±1 sample SD across selection seeds", fontsize=11)
    save_figure(fig, figures, stem)


def accuracy_bars(summary, names, definitions, figures, stem, title, final_vs_best=False):
    table = summary.set_index("config_id").reindex(names).dropna(subset=["n_runs"])
    if table.empty:
        return
    fields = [("final_val_accuracy", "Final validation"), ("test_accuracy", "Final test")]
    if final_vs_best:
        fields = [("test_accuracy", "Epoch-15 test (primary)"),
                  ("best_checkpoint_test_accuracy", "Best-validation checkpoint test (supplement)")]
    fig, ax = plt.subplots(figsize=(max(8, 1.7 * len(table)), 4.7))
    x = np.arange(len(table))
    for offset, (field, legend) in zip([-0.19, 0.19], fields):
        if f"{field}_mean" not in table:
            continue
        ax.bar(x + offset, 100 * table[f"{field}_mean"], 0.36,
               yerr=100 * table[f"{field}_std"].fillna(0), capsize=4, label=legend)
    ax.set(xticks=x, xticklabels=[label(definitions[name]) for name in table.index],
           ylabel="Accuracy (%)", ylim=(0, 100), title=title)
    ax.tick_params(axis="x", labelsize=8, rotation=12)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(fontsize=8)
    fig.text(0.5, 0.01, "Error bars are ±1 sample SD over selection seeds, not confidence intervals.", ha="center", fontsize=9)
    save_figure(fig, figures, stem)


def size_curve(summary, names, figures):
    table = summary[summary.config_id.isin(names)].sort_values("non_embedding_params")
    if table.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 4.7))
    for metric, legend in [("final_val_accuracy", "Final validation"), ("test_accuracy", "Final test")]:
        if f"{metric}_mean" not in table:
            continue
        ax.errorbar(table.non_embedding_params, table[f"{metric}_mean"] * 100,
                    yerr=table[f"{metric}_std"].fillna(0) * 100, marker="o", capsize=4, label=legend)
    for row in table.itertuples():
        ax.annotate(f"h={row.hidden_size}", (row.non_embedding_params, row.final_val_accuracy_mean * 100),
                    xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8)
    ax.set(xscale="log", xlabel="Non-embedding parameters (log scale)", ylabel="Accuracy (%)",
           title="LSTM width sweep: final epoch 15, fixed dropout")
    ax.legend(); ax.grid(alpha=0.2)
    fig.text(0.5, 0.01, "±1 sample SD across selection seeds; embedding dimension and vocabulary are shared.", ha="center", fontsize=9)
    save_figure(fig, figures, "stage2_size_vs_parameters")


def regularization_curve(summary, names, figures):
    table = summary[summary.config_id.isin(names)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), sharey=True)
    control = table[table.regularization.eq("none")]
    for ax, regularizer in zip(axes, ["l1", "l2"]):
        selected = table[table.regularization.eq(regularizer)].sort_values("reg_lambda")
        for metric, legend, color in [("final_val_accuracy", "Final validation", "C0"), ("test_accuracy", "Final test", "C1")]:
            if f"{metric}_mean" not in table:
                continue
            if not selected.empty:
                ax.errorbar(selected.reg_lambda, 100 * selected[f"{metric}_mean"],
                            yerr=100 * selected[f"{metric}_std"].fillna(0), marker="o", capsize=4,
                            label=legend, color=color)
            if len(control) == 1:
                ax.axhline(100 * control.iloc[0][f"{metric}_mean"], color=color, linestyle="--", alpha=0.6,
                           label=legend + ", no penalty")
        ax.set(xscale="log", xlabel="Penalty coefficient λ", ylabel="Accuracy (%)", title=regularizer.upper())
        ax.grid(alpha=0.2); ax.legend(fontsize=7)
    fig.suptitle("L1/L2 sweep at fixed selected width and dropout; error bars = ±1 seed SD", fontsize=11)
    save_figure(fig, figures, "stage3_regularization_strength")


def gradient_curves(runs, names, seeds, definitions, figures):
    if not names:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for index, name in enumerate(names):
        frames = [run["gradients"].set_index("step") for (config, seed), run in runs.items()
                  if config == name and seed in seeds]
        if not frames:
            continue
        for ax, field in zip(axes, ["total_norm_pre_clip", "recurrent_rms"]):
            if any(field not in frame for frame in frames):
                raise ValueError(f"{name}: gradient metric {field} is missing")
            values = pd.concat([frame[field].rolling(31, min_periods=1).median() for frame in frames], axis=1)
            mean, std = values.mean(axis=1), values.std(axis=1, ddof=1).fillna(0)
            color = f"C{index}"
            ax.plot(mean.index, mean.clip(lower=1e-20), label=label(definitions[name]), color=color)
            ax.fill_between(mean.index, (mean - std).clip(lower=1e-20), (mean + std).clip(lower=1e-20), color=color, alpha=0.15)
            ax.set(yscale="log", xlabel="Optimizer step", ylabel=field.replace("_", " "))
            ax.grid(alpha=0.2); ax.legend(fontsize=8)
    fig.suptitle("Dropout-0, no-penalty same-width comparison: pre-clipping gradients\n31-step rolling medians; bands = ±1 sample SD across seeds", fontsize=11)
    save_figure(fig, figures, "stage1_training_gradients")


def subgroup_tables(runs, test, seeds, output):
    negation = test.text.map(lambda text: bool(NEGATION.search(text))).to_numpy()
    lengths = test.text.map(lambda text: len(text.lower().split())).to_numpy()
    subsets = {"all": np.ones(len(test), dtype=bool), "negation": negation, "no_negation": ~negation,
               "length_01_10": lengths <= 10, "length_11_20": (lengths >= 11) & (lengths <= 20),
               "length_21_30": (lengths >= 21) & (lengths <= 30), "length_31_50": (lengths >= 31) & (lengths <= 50),
               "length_51_plus": lengths >= 51}
    rows = []
    for (name, seed), run in runs.items():
        if seed not in seeds or run["predictions"] is None:
            continue
        correct = run["predictions"].pred.eq(test.label).to_numpy()
        for subset, mask in subsets.items():
            rows.append({"config_id": name, "seed": seed, "subset": subset, "n_examples": int(mask.sum()),
                         "accuracy": float(correct[mask].mean()) if mask.any() else np.nan})
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "subgroup_runs.csv", index=False)
    if not frame.empty:
        frame.groupby(["config_id", "subset"], sort=False).agg(n_runs=("seed", "nunique"),
            n_examples=("n_examples", "first"), accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std")).reset_index().to_csv(output / "subgroup_summary.csv", index=False)
    return subsets


def canonical_outputs(runs, manifest, test, subsets, output, results_dir, complete):
    final = manifest.get("decisions", {}).get("regularization", {}).get("selected_config_id")
    size_control = manifest.get("decisions", {}).get("size", {}).get("selected_config_id")
    canonical = {}
    if complete:
        for name in ["nb", "lr"]:
            path = results_dir / f"preds_{name}.csv"
            if path.is_file():
                canonical[name] = read_predictions(path, test)
    named = [("lstm", final), ("rnn", "rnn_h128_d0"), ("lstm_size_none", size_control)]
    directory = output / "canonical_preds"
    if complete:
        directory.mkdir(exist_ok=True)
        for name, config in named:
            if config is not None and (config, 42) in runs:
                predictions = runs[(config, 42)]["predictions"]
                if predictions is not None:
                    canonical[name] = predictions
                    predictions[["text", "label", "pred"]].to_csv(directory / f"preds_{name}.csv", index=False)
        if final is not None and (final, 42) in runs and runs[(final, 42)]["best_predictions"] is not None:
            runs[(final, 42)]["best_predictions"][["text", "label", "pred"]].to_csv(
                directory / "preds_lstm_best_checkpoint_supplement.csv", index=False)
    rows = []
    for name, frame in canonical.items():
        correct = frame.pred.eq(test.label).to_numpy()
        row = {"model": name, "seed": 42 if name not in {"nb", "lr"} else None,
               "endpoint": "final_epoch" if name not in {"nb", "lr"} else "TF-IDF baseline"}
        for subset in ["all", "negation", "no_negation"]:
            mask = subsets[subset]
            row[f"{subset}_n"] = int(mask.sum())
            row[f"{subset}_accuracy"] = float(correct[mask].mean()) if mask.any() else np.nan
        rows.append(row)
    comparison = pd.DataFrame(rows)
    comparison.to_csv(output / "baseline_comparison_seed42.csv", index=False)
    cases = []
    if "lstm" in canonical and {"nb", "lr"}.issubset(canonical):
        lstm_ok = canonical["lstm"].pred.eq(test.label).to_numpy()
        both_wrong = canonical["nb"].pred.ne(test.label).to_numpy() & canonical["lr"].pred.ne(test.label).to_numpy()
        both_right = canonical["nb"].pred.eq(test.label).to_numpy() & canonical["lr"].pred.eq(test.label).to_numpy()
        for category, mask in [("lstm_right_both_baselines_wrong", lstm_ok & both_wrong),
                               ("lstm_wrong_both_baselines_right", ~lstm_ok & both_right),
                               ("all_three_wrong", ~lstm_ok & both_wrong)]:
            for is_negation in [True, False]:
                for index in np.flatnonzero(mask & (subsets["negation"] == is_negation))[:3]:
                    row = {"category": category, "row_id": int(index), "text": test.iloc[index].text,
                           "label": int(test.iloc[index].label), "has_negation": is_negation}
                    row.update({"pred_" + name: int(frame.iloc[index].pred) for name, frame in canonical.items()})
                    cases.append(row)
    pd.DataFrame(cases).to_csv(output / "error_cases.csv", index=False)
    return comparison


def confirmation_tables(runs, manifest, definitions, output):
    confirmation = manifest.get("confirmation", {})
    if not confirmation:
        return pd.DataFrame()
    names, extra = confirmation.get("config_ids", []), confirmation.get("seeds", [])
    selected = {(name, seed): run for (name, seed), run in runs.items() if name in names and seed in extra}
    if selected:
        frame, summary, _ = summarize(selected, extra, definitions)
        frame.to_csv(output / "confirmation_runs.csv", index=False)
        summary.to_csv(output / "confirmation_summary.csv", index=False)
    all_seeds = manifest["seeds"] + extra
    combined = {(name, seed): run for (name, seed), run in runs.items() if name in names and seed in all_seeds}
    if not combined:
        return pd.DataFrame()
    _, summary, _ = summarize(combined, all_seeds, definitions)
    summary.to_csv(output / "robustness_5seed.csv", index=False)
    return summary


def previous_study_comparison(runs, seeds, previous_output, output):
    """Describe endpoint/budget changes without feeding old test scores to selection."""
    initial = ["rnn_h128_d0", "lstm_h128_d0", "rnn_h304_d0", "lstm_h128_d02", "lstm_h128_d05"]
    rows = []
    for name in initial:
        for seed in seeds:
            if (name, seed) not in runs or not runs[(name, seed)]["metrics"]["test_evaluated"]:
                continue
            directory = previous_output / "runs" / f"{name}_seed{seed}"
            path = directory / "metrics.json"
            config_path = directory / "config.json"
            if not path.is_file() or not config_path.is_file():
                continue
            old, old_config = json.loads(path.read_text()), json.loads(config_path.read_text())
            run = runs[(name, seed)]
            if not old.get("complete") or old_config.get("data_sha256") != run["config"]["data_sha256"]:
                continue
            if old_config.get("vocab_sha256") != run["config"].get("vocab_sha256"):
                continue
            current = run["metrics"]
            rows.append({"config_id": name, "seed": seed,
                         "old_epochs_trained": old.get("epochs_trained"),
                         "old_best_epoch": old["best_epoch"], "new_epochs_trained": current["epochs_trained"],
                         "new_best_epoch": current["best_epoch"],
                         "old_earlystop_best_test_accuracy": old["test_accuracy"],
                         "new_epoch15_test_accuracy": current["test_accuracy"],
                         "new_best_checkpoint_test_accuracy": current["best_checkpoint_test_accuracy"],
                         "old_final_vs_new_final_comparable": False})
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "early_stopping_vs_fixed15.csv", index=False)
    if frame.empty:
        return frame
    fields = ["old_epochs_trained", "old_best_epoch", "new_epochs_trained", "new_best_epoch",
              "old_earlystop_best_test_accuracy", "new_epoch15_test_accuracy", "new_best_checkpoint_test_accuracy"]
    summary = frame.groupby("config_id", sort=False)[fields].agg(["mean", "std"])
    summary.columns = [f"{field}_{stat}" for field, stat in summary.columns]
    summary.insert(0, "n_paired_seeds", frame.groupby("config_id", sort=False).size())
    summary = summary.reset_index()
    summary.to_csv(output / "early_stopping_vs_fixed15_summary.csv", index=False)
    return summary


def result_table(summary):
    rows = []
    for row in summary.itertuples(index=False):
        item = {"Configuration": row.config_id, "n": row.n_runs, "n test evaluated": row.n_test_evaluated}
        for field, title in [("final_val_accuracy", "Final val (%)"), ("test_accuracy", "Final test (%)"),
                             ("test_negation_accuracy", "Negation test (%)"),
                             ("best_checkpoint_test_accuracy", "Best-checkpoint test (%) [supplement]")]:
            mean, std = getattr(row, field + "_mean", np.nan), getattr(row, field + "_std", np.nan)
            item[title] = (f"{100 * mean:.2f} ± {100 * std:.2f}" if pd.notna(mean) and pd.notna(std)
                           else f"{100 * mean:.2f} (one run)" if pd.notna(mean) else "pending")
        rows.append(item)
    return pd.DataFrame(rows)


def regularization_conclusion(manifest, runs):
    selected = manifest.get("decisions", {}).get("regularization", {}).get("selected_config_id")
    control = manifest.get("decisions", {}).get("size", {}).get("selected_config_id")
    if selected is None or control is None:
        return ""
    if selected == control:
        return ("## Frozen regularization choice versus the no-penalty control\n\n"
                "Validation selection retained the no-penalty control. No L1/L2 candidate was selected; "
                "test outcomes do not enter this decision.")
    original = manifest["seeds"]
    extra = manifest.get("confirmation", {}).get("seeds", [])
    groups = [("Selection seeds", original), ("Extra confirmation seeds", extra),
              ("All frozen-configuration seeds", original + extra)]
    rows = []
    differences = []
    for group_name, seeds in groups:
        if not seeds or any((name, seed) not in runs or not runs[(name, seed)]["metrics"]["test_evaluated"]
                            for name in [selected, control] for seed in seeds):
            continue
        item = {"Seed group": group_name, "Seeds": ", ".join(map(str, seeds))}
        means = {}
        for name, role in [(selected, "Selected"), (control, "No penalty")]:
            for field, endpoint in [("final_val_accuracy", "validation"), ("test_accuracy", "test")]:
                values = pd.Series([runs[(name, seed)]["metrics"][field] for seed in seeds])
                means[(role, endpoint)] = float(values.mean())
                item[f"{role} {endpoint} (%)"] = f"{100 * values.mean():.2f} ± {100 * values.std(ddof=1):.2f}"
        delta = 100 * (means[("Selected", "test")] - means[("No penalty", "test")])
        item["Selected − control test (pp)"] = f"{delta:+.2f}"
        differences.append(delta)
        rows.append(item)
    if not rows:
        return ""
    if all(value <= 0 for value in differences):
        conclusion = ("The validation-selected penalty does **not** improve mean final-epoch test accuracy over "
                      "the no-penalty control in any displayed seed group. Its validation advantage did not "
                      "translate into a test-accuracy benefit, and the extra-seed check does not support "
                      "calling the selected L1/L2 model stronger. This is a result for this dataset and "
                      "training protocol, not evidence that regularization is universally harmful.")
    else:
        conclusion = ("Read the validation and test differences separately and alongside the displayed seed "
                      "variation. A validation-selected penalty need not improve test accuracy; a small "
                      "difference does not establish a reliable generalization benefit.")
    return ("## Frozen regularization choice versus the no-penalty control\n\n"
            + f"Selected configuration: `{selected}`. Matched no-penalty control: `{control}`. "
            "The mean ± sample SD figures below always use the final epoch.\n\n"
            + markdown_table(pd.DataFrame(rows)) + "\n\n" + conclusion
            + " The recorded validation selection remains unchanged. Test or confirmation scores are "
            "not used to replace the selected configuration; the control remains a reported comparison.")


def write_report(output, manifest, definitions, summary, parameters, decisions, comparison, robustness, previous, runs, missing, complete, test_count):
    staged_tables = []
    for stage in manifest["stages"]:
        table = summary[summary.config_id.isin(stage["config_ids"])]
        staged_tables.append(f"## {stage['id']}: {stage.get('name', stage['id'])}\n\n" + markdown_table(result_table(table)))
    declaration = ("**COMPLETE: all declared staged and confirmation runs are evaluated.**" if complete else
                   "**PARTIAL REPORT: a stage, decision, run, or deferred test evaluation remains unfinished. No canonical predictions were published by this invocation.**")
    final = manifest.get("decisions", {}).get("regularization", {}).get("selected_config_id")
    observations = []
    indexed = summary.set_index("config_id")
    if all(name in indexed.index for name in ["rnn_h128_d0", "lstm_h128_d0"]):
        if "test_accuracy_mean" in indexed:
            difference = 100 * (indexed.loc["lstm_h128_d0", "test_accuracy_mean"] - indexed.loc["rnn_h128_d0", "test_accuracy_mean"])
            observations.append(f"At equal hidden width 128, the epoch-15 LSTM minus RNN mean test difference is {difference:+.2f} percentage points.")
    if all(name in indexed.index for name in ["rnn_h304_d0", "lstm_h128_d0"]) and "test_accuracy_mean" in indexed:
        difference = 100 * (indexed.loc["lstm_h128_d0", "test_accuracy_mean"] - indexed.loc["rnn_h304_d0", "test_accuracy_mean"])
        observations.append(f"At approximately matched non-embedding parameter count, the epoch-15 LSTM minus RNN difference is {difference:+.2f} percentage points.")
    if final in indexed.index and "test_accuracy_mean" in indexed and pd.notna(indexed.loc[final, "test_accuracy_mean"]):
        value = 100 * indexed.loc[final, "test_accuracy_mean"]
        observations.append(f"The validation-selected final configuration is `{final}`; its three-selection-seed final-epoch mean test accuracy is {value:.2f}%.")
        for baseline in ["nb", "lr"]:
            selected = comparison[comparison.model.eq(baseline)] if not comparison.empty else pd.DataFrame()
            if not selected.empty:
                baseline_accuracy = 100 * selected.iloc[0].all_accuracy
                observations.append(f"The saved TF-IDF {baseline.upper()} baseline is {baseline_accuracy:.2f}%; the selected neural mean minus this baseline is {value - baseline_accuracy:+.2f} percentage points (descriptive comparison).")
    protocol = next(iter(runs.values()))["config"]
    steps = next(iter(runs.values()))["metrics"]["optimizer_steps"]
    confirmation = manifest.get("confirmation", {})
    comparison_table = comparison.copy()
    for field in ["all_accuracy", "negation_accuracy", "no_negation_accuracy"]:
        if field in comparison_table:
            comparison_table[field] = comparison_table[field].map(lambda value: f"{100 * value:.2f}%")
    report = f"""# B handoff: fixed-15-epoch staged RNN/LSTM study

{declaration}

## Protocol and interpretation

This is an **exploratory, sequential validation-tuning study** on the shared SST-2 splits. The same test set was already evaluated in the previous project experiments. Deferred testing in this staged run separates the current decisions from current test scores, but does not restore an untouched confirmatory test set. “Stable” means consistency across the reported training seeds; it does not guarantee superiority to TF-IDF or statistical significance.

Every run uses exactly **15 epochs and {steps:,} optimizer updates**, with early stopping disabled. The final epoch is the primary endpoint for validation ranking, test metrics, learning curves and canonical predictions. The best-validation checkpoint from within those 15 epochs is retained only as a clearly labelled supplementary endpoint; it does not replace the epoch-15 comparison. Shared training settings include Adam, learning rate {protocol['learning_rate']:g}, batch size {protocol['batch_size']}, gradient clipping {protocol['clip_grad_norm']:g}, learned 128-dimensional embeddings, and a single unidirectional recurrent layer. Vocabulary and preprocessing are fitted using training data only. Parameters, data/vocabulary/source hashes, initial embeddings within each seed, all 15 epoch records, and every optimizer step are audited before summarization.

Selection seeds: {manifest['seeds']}. Configuration ranking is descending **mean final validation accuracy**, then ascending **mean final validation BCE**, **non-embedding parameters**, and **configuration id**. Mean accuracy is rounded to 12 decimal places only for ranking, to remove binary floating-point noise when seed totals are exactly equal. Stage 1 chooses dropout among the declared LSTM candidates; stage 2 freezes dropout and selects width; stage 3 freezes both and selects regularization. Reused configurations refer to the same saved runs rather than independent retrainings. The manifest records the stage dependencies and the exact candidate sets.

L1 and L2 act on encoder and classifier **matrix weights only**; embeddings and biases are excluded. The objectives are `BCE + λ Σ|w|` for L1 and `BCE + (λ/2) Σw²` for L2. These are unnormalized sums, so coefficient strength depends on parameter count. Adam uses no weight decay. Training and validation `loss` curves are evaluation-mode **BCE only**, while online objective/penalty columns separately record regularized optimization. Therefore the plotted BCE curves remain comparable between penalties.

L1/L2 do not change the nominal parameter count. The recorded near-zero weight fraction describes weight values, not pruning or sparse execution. These models still use dense matrices; a higher near-zero fraction does not establish fewer FLOPs or faster inference. `parameters.csv` lists both total and non-embedding parameter counts for each width and regularization configuration.

The tables report **mean ± sample standard deviation across training seeds**. These SDs describe training randomness, not confidence intervals or test-sample uncertainty. This study is staged rather than a full factorial search: conclusions about one dropout, width, or penalty are conditional on the preceding stage's selection.

{chr(10).join(staged_tables)}

## Audited validation decisions

{markdown_table(decisions) if not decisions.empty else 'No completed decision is available.'}

## Observations from the saved outputs

{chr(10).join('- ' + text for text in observations) if observations else 'Test observations are pending.'}

{regularization_conclusion(manifest, runs)}

## Parameter accounting

{markdown_table(parameters)}

Shared embeddings are counted separately from recurrent/classifier weights. Same-width RNN/LSTM comparison and parameter-matched RNN/LSTM comparison answer different questions. Parameter matching changes representation width. Equal epochs control data exposure and update count, not FLOPs or wall time. Training time includes the recorded implementation's evaluation and logging and should not be interpreted as a hardware-independent cost.

## Final versus best-validation checkpoint

`endpoint_comparison.csv` explicitly separates the final-epoch primary metrics from the within-run best-validation-checkpoint supplement. `figures/final_vs_best_checkpoint.png` displays selected architecture/stage winners. An apparent improvement from choosing a checkpoint should be described as checkpoint selection, not an effect of width, dropout or L1/L2.

The old early-stopping study and the new epoch-15 endpoint also differ in training budget and checkpoint-selection policy. `early_stopping_vs_fixed15.csv` pairs seeds for the original five configurations; `early_stopping_vs_fixed15_summary.csv` gives their means and sample SDs. Columns distinguish **old early-stop best checkpoint**, **new epoch-15 final checkpoint**, and **new within-15-epoch best-validation checkpoint**. These test comparisons are explanatory supplements and never enter staged selection. {f'{int(previous.n_paired_seeds.sum())} paired seed/configuration records passed matching dataset and vocabulary provenance.' if not previous.empty else 'No matching previous-study records were available for this invocation.'}

## Canonical predictions and TF-IDF comparison

The saved test set has {test_count} examples. Canonical neural predictions use **fixed seed 42 and the final epoch**; they are separate from the three-seed means above. They are written only under `canonical_preds/`. This script does not overwrite the previous study, the team's root `preds_*.csv`, or the old report. The best-checkpoint supplement has a separate filename.

{markdown_table(comparison_table) if not comparison_table.empty else 'Canonical predictions are pending.'}

The existing NB/LR baselines use TF-IDF **unigrams and bigrams**, so they can capture local expressions such as “not good.” The shared lexical negation regex is `{NEGATION.pattern}`. `subgroup_summary.csv` gives sample counts and final-epoch scores for negation/non-negation and whitespace-token length groups. A lexical negation subset does not prove semantic understanding of negation. `error_cases.csv` includes both successes and failures relative to the two baselines, using the first cases in original test order within each category.

## Extra-seed robustness check

Confirmation configurations: {confirmation.get('config_ids', [])}; extra seeds: {confirmation.get('seeds', [])}. These runs are excluded from all hyperparameter decisions and the main three-seed tables. `confirmation_summary.csv` isolates the extra seeds; `robustness_5seed.csv` combines the original and extra seeds only for the frozen final configuration and its declared no-penalty control. The combined table below reports actual available counts; it is not a new selection procedure.

{markdown_table(result_table(robustness)) if not robustness.empty else 'Confirmation outputs are pending or not declared.'}

## Gradient evidence

`figures/stage1_training_gradients.png` compares the no-dropout, no-penalty same-width models before clipping. Curves use a 31-step rolling median; bands are ±1 seed SD. Recurrent gradient RMS reduces the mechanical effect of parameter count. Global parameter-gradient norms depend on convergence, batches, loss scaling and parameterization, and do not alone demonstrate temporal vanishing gradients. Regularized objective gradients also include penalty gradients, so their magnitude should not be interpreted as evidence of improved memory. A temporal-gradient probe, if produced separately, must distinguish LSTM hidden and cell paths and document its state normalization and sample support.

LSTM hidden-state gradients do not contain every path directly along the cell states, so hidden-state decay alone cannot establish worse overall gradient propagation or memory. Hidden and cell gradients are normalized within their own state paths and must be interpreted separately. Any diagnostics below use the checkpoint role declared in their own protocol; the staged runner requests the final-epoch checkpoint.

{diagnostic_sections(output)}

## Deliverables for C

- `stages.json`, `configs.json`, `validation_decisions.csv`: candidate sets, frozen decisions and reproducible ranking.
- `runs.csv`, `summary.csv`, `stage*_summary.csv`, `parameters.csv`: primary selection-seed results and model size.
- `endpoint_comparison.csv`: final primary endpoint versus best-checkpoint supplement.
- `early_stopping_vs_fixed15.csv` and its summary: previous-study checkpoint/budget context, excluded from selection.
- `confirmation_runs.csv`, `confirmation_summary.csv`, `robustness_5seed.csv`: independent extra-seed checks, kept separate from selection.
- `canonical_preds/`, `baseline_comparison_seed42.csv`, `subgroup_*.csv`, `error_cases.csv`: auditable predictions, subsets and cases.
- `figures/*.png` and `figures/*.pdf`: learning curves, architecture/dropout, width/parameter, regularization, checkpoint and gradient figures.
- `runs/*/config.json`, `history.csv`, `gradients.csv`, `training_metrics.json`, `metrics.json`, checkpoints and endpoint predictions: raw reproducibility artifacts.

Missing or unevaluated run ids for this invocation: `{missing}`.
"""
    (output / "HANDOFF_TO_C.md").write_text(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "b_fixed15")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--configs-file", type=Path)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results", help="Read-only source for NB/LR predictions")
    parser.add_argument("--previous-output-dir", type=Path, default=ROOT / "results" / "b", help="Read-only previous early-stopping study")
    parser.add_argument("--allow-incomplete", action="store_true",
                        help="Allow a partial evaluated report after selection freeze (may use test data)")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    manifest, definitions = read_manifest(args.manifest or output / "stages.json", args.configs_file or output / "configs.json")
    if manifest.get("selection_frozen_before_test") is not True:
        raise SystemExit("Reporting reads test data for audits and is allowed only after staged selection is frozen; "
                         "use the runner's training_metrics.json for validation-only decisions.")
    test = pd.read_csv(args.data_dir / "test.csv", keep_default_na=False)
    if not {"text", "label"}.issubset(test) or not test.label.isin([0, 1]).all():
        raise ValueError("Invalid test text,label dataset")
    test["label"] = test.label.astype(int)
    runs, missing, common = load_runs(output, manifest, definitions, test, args.allow_incomplete)
    for split in ["train", "validation", "test"]:
        path = args.data_dir / f"{split}.csv"
        if path.is_file() and sha256(path) != common["data_sha256"].get(split):
            raise ValueError(f"{path}: current data does not match recorded provenance")
    frame, summary, parameters = summarize(runs, manifest["seeds"], definitions)
    decisions = audit_decisions(manifest, definitions, summary)
    decision_complete = all(manifest.get("decisions", {}).get(key, {}).get("selected_config_id")
                            for key in ["dropout", "size", "regularization"])
    complete = (not missing and decision_complete and len(manifest["stages"]) >= 3
                and manifest.get("selection_frozen_before_test") is True)
    if not complete and not args.allow_incomplete:
        raise SystemExit("The staged manifest or decisions are unfinished; use --allow-incomplete for a partial report")
    output.mkdir(parents=True, exist_ok=True)
    figures = output / "figures"; figures.mkdir(exist_ok=True)
    frame.to_csv(output / "runs.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    parameters.to_csv(output / "parameters.csv", index=False)
    decisions.to_csv(output / "validation_decisions.csv", index=False)
    endpoint_columns = ["config_id", "n_runs", "n_test_evaluated"] + [field for field in summary if
        any(field.startswith(prefix) for prefix in ["final_val_", "best_val_", "test_", "best_checkpoint_test_", "best_epoch_"])]
    summary[endpoint_columns].to_csv(output / "endpoint_comparison.csv", index=False)
    seeds = manifest["seeds"]
    main_names = []
    for index, stage in enumerate(manifest["stages"]):
        names = stage["config_ids"]
        stage_summary = summary[summary.config_id.isin(names)]
        stage_summary.to_csv(output / f"{stage['id']}_summary.csv", index=False)
        if index == 2:
            columns = ["config_id", "regularization", "reg_lambda", "non_embedding_params"] + [
                field for field in summary if any(field.startswith(prefix + "_") for prefix in WEIGHT_METRICS)]
            stage_summary[columns].to_csv(output / "regularization_weight_statistics.csv", index=False)
        if index == 0:
            main_names = [name for name in names if name in {"rnn_h128_d0", "lstm_h128_d0", "rnn_h304_d0"}]
            accuracy_bars(summary, main_names, definitions, figures, "stage1_architecture", "Fixed-15-epoch architecture comparisons")
            same_width = [name for name in main_names if definitions[name]["hidden_size"] == 128]
            learning_curves(runs, same_width, seeds, definitions, figures, "stage1_architecture_learning", "Same-width RNN/LSTM")
            gradient_curves(runs, same_width, seeds, definitions, figures)
            lstm_names = [name for name in names if definitions[name]["kind"] == "lstm"]
            accuracy_bars(summary, lstm_names, definitions, figures, "stage1_dropout", "LSTM dropout: final epoch 15")
            learning_curves(runs, lstm_names, seeds, definitions, figures, "stage1_dropout_learning", "LSTM dropout ablation")
        elif index == 1:
            size_curve(summary, names, figures)
            learning_curves(runs, names, seeds, definitions, figures, "stage2_width_learning", "LSTM width sweep")
        elif index == 2:
            regularization_curve(summary, names, figures)
            representatives = []
            for regularizer in ["none", "l1", "l2"]:
                candidates = [name for name in names if definitions[name].get("regularization", "none") == regularizer]
                chosen = select(summary, candidates, len(seeds)) if candidates else None
                if chosen:
                    representatives.append(chosen)
            learning_curves(runs, representatives, seeds, definitions, figures, "stage3_regularization_learning",
                            "No penalty and validation-selected L1/L2 candidates")
    stage_winners = [decision.get("selected_config_id") for decision in manifest.get("decisions", {}).values() if isinstance(decision, dict)]
    endpoint_names = list(dict.fromkeys(main_names + [name for name in stage_winners if name in definitions]))
    accuracy_bars(summary, endpoint_names, definitions, figures, "final_vs_best_checkpoint", "Fixed final endpoint versus checkpoint-selection supplement", True)
    subsets = subgroup_tables(runs, test, seeds, output)
    comparison = canonical_outputs(runs, manifest, test, subsets, output, args.results_dir, complete)
    robustness = confirmation_tables(runs, manifest, definitions, output)
    previous = previous_study_comparison(runs, seeds, args.previous_output_dir, output)
    write_report(output, manifest, definitions, summary, parameters, decisions, comparison, robustness, previous, runs, missing, complete, len(test))
    status = {"complete": complete, "primary_endpoint": "final_epoch", "epochs": 15,
              "selection_seeds": seeds, "missing_or_unevaluated_runs": [{"config_id": name, "seed": seed} for name, seed in missing],
              "canonical_predictions_directory": str(output / "canonical_preds") if complete else None,
              "root_predictions_modified": False}
    (output / "summary_status.json").write_text(json.dumps(status, indent=2) + "\n")
    print(f"{'COMPLETE' if complete else 'PARTIAL'}: summarized {len(frame)} selection runs; {len(missing)} runs missing/unevaluated.", flush=True)
    print(f"C handoff: {output / 'HANDOFF_TO_C.md'}", flush=True)


if __name__ == "__main__":
    main()
