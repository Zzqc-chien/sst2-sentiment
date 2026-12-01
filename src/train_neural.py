"""Reproducible SST-2 RNN/LSTM architecture and dropout experiments.

Run all 15 experiments: python src/train_neural.py
Quick pipeline check: python src/train_neural.py --smoke --configs lstm_h128_d0 --seeds 42
Fixed-budget search: --epochs 15 --no-early-stopping --defer-test --config-file configs.json
After freezing selection: --evaluate-only --output-dir results/b_fixed15
Legacy mode selects a validation checkpoint; fixed-budget mode uses the final epoch.
Both final and best validation checkpoints are retained, with separate test results.
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import re
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

try:
    from .data import DATA_DIR
    from .neural import (SentimentRNN, TextDataset, build_vocab, load_checkpoint,
                         make_loader, tokenize)
    from .lr_schedule import (compute_warmup_steps, learning_rate_factor,
                              set_optimizer_learning_rates, validate_schedule_parameters)
except ImportError:
    from data import DATA_DIR
    from neural import (SentimentRNN, TextDataset, build_vocab, load_checkpoint,
                        make_loader, tokenize)
    from lr_schedule import (compute_warmup_steps, learning_rate_factor,
                             set_optimizer_learning_rates, validate_schedule_parameters)


ROOT = Path(__file__).resolve().parent.parent
CONFIGS = {
    "rnn_h128_d0": {"kind": "rnn", "hidden_size": 128, "dropout": 0.0},
    "lstm_h128_d0": {"kind": "lstm", "hidden_size": 128, "dropout": 0.0},
    "rnn_h304_d0": {"kind": "rnn", "hidden_size": 304, "dropout": 0.0},
    "lstm_h128_d02": {"kind": "lstm", "hidden_size": 128, "dropout": 0.2},
    "lstm_h128_d05": {"kind": "lstm", "hidden_size": 128, "dropout": 0.5},
}
# Exactly the same heuristic as src/error_analysis.py; this is a lexical subset,
# not an annotation of compositional negation understanding.
NEGATION = re.compile(
    r"\b(not|no|never|nothing|none|nobody|neither|nor|cannot|without)\b|n't",
    re.IGNORECASE,
)
MAX_LENGTH = 128
EMBEDDING_DIM = 128
BATCH_SIZE = 64
LEARNING_RATE = 0.001
GRAD_CLIP = 1.0
SCHEMA_VERSION = 2
REGULARIZATION_SCOPE = (
    "encoder and classifier matrix weights only; excludes all embedding parameters and biases"
)


def regularized_parameters(model):
    return [parameter for module in (model.encoder, model.classifier)
            for name, parameter in module.named_parameters()
            if name.rsplit(".", 1)[-1].startswith("weight") and parameter.ndim >= 2]


def regularization_penalty(model, kind, strength):
    """Explicit L1 or half-squared L2 on non-embedding matrix weights only."""
    if kind not in {"none", "l1", "l2"} or not np.isfinite(strength) or strength < 0:
        raise ValueError("regularization must be none/l1/l2 with finite nonnegative strength")
    weights = regularized_parameters(model)
    if kind == "none" or strength == 0:
        return weights[0].new_zeros(())
    if kind == "l1":
        return strength * torch.stack([weight.abs().sum() for weight in weights]).sum()
    return (strength / 2) * torch.stack([weight.square().sum() for weight in weights]).sum()


@torch.no_grad()
def final_weight_statistics(model, kind, strength):
    weights = [parameter.detach().cpu().double() for parameter in regularized_parameters(model)]
    count = sum(weight.numel() for weight in weights)
    return {
        "regularized_parameter_count": count,
        "final_weight_l1_sum": sum(weight.abs().sum().item() for weight in weights),
        "final_weight_l2_squared_sum": sum(weight.square().sum().item() for weight in weights),
        "final_near_zero_fraction_abs_lt_1e_3":
            sum((weight.abs() < 1e-3).sum().item() for weight in weights) / count,
        "final_regularization_penalty": regularization_penalty(model, kind, strength).item(),
    }


def write_json(path, value):
    """Atomic JSON prevents a partial metrics file from looking like completion."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def hash_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def hash_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def module_hash(module):
    """Fingerprint initial component values without advancing any RNG."""
    digest = hashlib.sha256()
    for name, tensor in module.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def parameter_counts(model):
    counts = {name + "_params": sum(p.numel() for p in module.parameters())
              for name, module in (("embedding", model.embedding),
                                   ("recurrent", model.encoder),
                                   ("classifier", model.classifier))}
    counts["total_params"] = sum(p.numel() for p in model.parameters())
    counts["non_embedding_params"] = counts["recurrent_params"] + counts["classifier_params"]
    counts["trainable_params"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    counts["embedding_trainable_params"] = sum(p.numel() for p in model.embedding.parameters()
                                              if p.requires_grad)
    return counts


def build_optimizer(model, learning_rate=LEARNING_RATE, embedding_learning_rate=None):
    """Build Adam with an optional lower embedding rate and auditable groups.

    Equal rates retain the previous single group and model parameter order.
    Frozen parameters never enter an optimizer group.
    """
    embedding_learning_rate = (learning_rate if embedding_learning_rate is None
                               else embedding_learning_rate)
    for name, value in (("learning_rate", learning_rate),
                        ("embedding_learning_rate", embedding_learning_rate)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be a positive finite number")
    embedding = [parameter for parameter in model.embedding.parameters() if parameter.requires_grad]
    non_embedding = [parameter for name, parameter in model.named_parameters()
                     if not name.startswith("embedding.") and parameter.requires_grad]
    if embedding and embedding_learning_rate != learning_rate:
        groups = [{"params": embedding, "lr": float(embedding_learning_rate)},
                  {"params": non_embedding, "lr": float(learning_rate)}]
        names = ["embedding", "encoder_classifier"]
        optimizer = torch.optim.Adam(groups, lr=float(learning_rate), weight_decay=0.0)
    else:
        parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
        optimizer = torch.optim.Adam(parameters, lr=float(learning_rate), weight_decay=0.0)
        names = ["all_trainable" if embedding else "encoder_classifier"]
    metadata = [{"name": name, "learning_rate": group["lr"],
                 "parameter_count": sum(parameter.numel() for parameter in group["params"])}
                for name, group in zip(names, optimizer.param_groups)]
    return optimizer, metadata


def gradient_stats(model):
    """Pre-clipping norms; inactive/frozen gradient groups have RMS zero."""
    sums = []
    sizes = []
    for module in (model.embedding, model.encoder, model.classifier):
        gradients = [p.grad.detach() for p in module.parameters() if p.grad is not None]
        sums.append(torch.stack([grad.float().square().sum() for grad in gradients]).sum()
                    if gradients else next(module.parameters()).new_zeros(()))
        sizes.append(sum(grad.numel() for grad in gradients))
    values = torch.stack(sums).cpu().tolist()
    return {
        "total_norm_pre_clip": float(sum(values) ** 0.5),
        "embedding_rms": float((values[0] / sizes[0]) ** 0.5) if sizes[0] else 0.0,
        "recurrent_rms": float((values[1] / sizes[1]) ** 0.5) if sizes[1] else 0.0,
        "classifier_rms": float((values[2] / sizes[2]) ** 0.5) if sizes[2] else 0.0,
    }


@torch.no_grad()
def evaluate(model, loader, device):
    """Always evaluate the complete supplied split with dropout disabled."""
    model.eval()
    loss_sum = 0.0
    correct = 0
    count = 0
    probabilities = []
    for input_ids, lengths, labels in loader:
        input_ids, labels = input_ids.to(device), labels.to(device)
        logits = model(input_ids, lengths)
        loss_sum += nn.functional.binary_cross_entropy_with_logits(
            logits, labels, reduction="sum").item()
        correct += ((logits >= 0) == labels.bool()).sum().item()
        count += labels.numel()
        probabilities.extend(torch.sigmoid(logits).cpu().tolist())
    if count == 0:
        raise ValueError("Evaluation split cannot be empty")
    return {"loss": loss_sum / count, "accuracy": correct / count,
            "probabilities": probabilities}


def split_statistics(frame, vocab):
    tokens = [tokenize(text) for text in frame.text]
    lengths = [len(sentence) for sentence in tokens]
    retained = [sentence[:MAX_LENGTH] for sentence in tokens]
    retained_tokens = sum(map(len, retained))
    unknown_counts = [sum(token not in vocab for token in sentence) for sentence in retained]
    return {
        "rows": len(frame),
        "positive_rows": int(frame.label.sum()),
        "empty_rows": sum(length == 0 for length in lengths),
        "truncated_rows": sum(length > MAX_LENGTH for length in lengths),
        "removed_tokens": sum(max(0, length - MAX_LENGTH) for length in lengths),
        "max_original_length": max(lengths, default=0),
        "mean_original_length": float(np.mean(lengths)) if lengths else None,
        "original_length_p50": float(np.percentile(lengths, 50)) if lengths else None,
        "original_length_p90": float(np.percentile(lengths, 90)) if lengths else None,
        "original_length_p95": float(np.percentile(lengths, 95)) if lengths else None,
        "retained_tokens": retained_tokens,
        "unknown_tokens": sum(unknown_counts),
        "unknown_token_rate": sum(unknown_counts) / retained_tokens if retained_tokens else None,
        "unknown_token_rate_definition": "unknown lexical tokens / retained lexical tokens; excludes synthetic empty UNK",
        "rows_with_unknown_tokens": sum(count > 0 for count in unknown_counts),
    }


def package_version(package):
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def validate_frame(frame, name):
    if frame.empty or not {"text", "label"}.issubset(frame.columns):
        raise ValueError(f"{name} must contain nonempty text,label columns")
    if frame.text.isna().any() or frame.label.isna().any():
        raise ValueError(f"{name} contains missing text or labels")
    if not frame.label.isin([0, 1]).all():
        raise ValueError(f"{name} labels must be 0 or 1")


def save_checkpoint(path, model, model_config, vocab, config, epoch, role,
                    val_metrics, best_epoch, best_accuracy, best_loss):
    checkpoint = {
        "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "model_config": model_config, "vocab": vocab, "max_length": MAX_LENGTH,
        "config": config, "epoch": epoch, "checkpoint_role": role,
        "val_accuracy": val_metrics["accuracy"], "val_loss": val_metrics["loss"],
        "best_epoch": best_epoch, "best_val_accuracy": best_accuracy,
        "best_val_loss": best_loss,
    }
    temporary = path.with_name(path.name + ".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def evaluate_trained_run(run_dir, test_frame, device, resume=True):
    """Evaluate saved final/best checkpoints without touching training or selection."""
    run_dir = Path(run_dir)
    config = json.loads((run_dir / "config.json").read_text())
    training = json.loads((run_dir / "training_metrics.json").read_text())
    fingerprint = hash_json(config)
    if not training.get("training_complete") or training.get("config_fingerprint") != fingerprint:
        raise ValueError(f"{run_dir}: incomplete training or mismatched configuration")
    expected_test_hash = config.get("data_sha256", {}).get("test")
    if expected_test_hash and hash_file(DATA_DIR / "test.csv") != expected_test_hash:
        raise ValueError(f"{run_dir}: test CSV no longer matches the recorded provenance")
    required = ["metrics.json", "predictions.csv", "predictions_best.csv", "predictions_final.csv"]
    if resume and all((run_dir / filename).is_file() for filename in required):
        metrics = json.loads((run_dir / "metrics.json").read_text())
        if metrics.get("test_evaluated") and metrics.get("config_fingerprint") == fingerprint:
            print(f"[{run_dir.name}] test evaluation complete, skipping", flush=True)
            return metrics
    if config.get("smoke"):
        test_frame = test_frame.iloc[:config.get("smoke_eval_size", 64)].reset_index(drop=True)
    validate_frame(test_frame, "test")
    checkpoint_metrics = {}
    prediction_frames = {}
    negation_mask = test_frame.text.map(lambda text: bool(NEGATION.search(str(text)))).to_numpy()
    for role, filename in (("final", "checkpoint_final.pt"), ("best", "checkpoint.pt")):
        model, checkpoint = load_checkpoint(run_dir / filename, device)
        if checkpoint["config"] != config:
            raise ValueError(f"{run_dir / filename}: checkpoint configuration mismatch")
        dataset = TextDataset(test_frame.text, test_frame.label, checkpoint["vocab"],
                              checkpoint["max_length"])
        loader = make_loader(dataset, config.get("batch_size", BATCH_SIZE),
                             seed=config["seed"] + 30000)
        result = evaluate(model, loader, device)
        probabilities = np.asarray(result["probabilities"])
        predictions = (probabilities >= 0.5).astype(int)
        correct = predictions == test_frame.label.to_numpy()
        subset_accuracy = lambda mask: float(correct[mask].mean()) if mask.any() else None
        checkpoint_metrics[role] = {
            "test_loss": result["loss"], "test_accuracy": result["accuracy"],
            "test_negation_accuracy": subset_accuracy(negation_mask),
            "test_no_negation_accuracy": subset_accuracy(~negation_mask),
        }
        prediction_frames[role] = pd.DataFrame({
            "row_id": np.arange(len(test_frame)), "text": test_frame.text.to_numpy(),
            "label": test_frame.label.to_numpy(), "pred": predictions,
            "prob_positive": probabilities,
        })
        prediction_frames[role].to_csv(run_dir / f"predictions_{role}.csv", index=False)
        del model
    endpoint = config.get("primary_endpoint", training["primary_endpoint"])
    primary = "final" if endpoint == "final_epoch" else "best"
    prediction_frames[primary].to_csv(run_dir / "predictions.csv", index=False)
    metrics = {
        **training, **checkpoint_metrics[primary], "complete": True,
        "training_complete": True, "test_evaluated": True,
        "test_rows": len(test_frame), "test_negation_rows": int(negation_mask.sum()),
        "test_no_negation_rows": int((~negation_mask).sum()),
        "test_evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation_device": str(device),
    }
    for role, result in checkpoint_metrics.items():
        for key, value in result.items():
            metrics[f"{role}_checkpoint_{key}"] = value
    write_json(run_dir / "metrics.json", metrics)
    print(f"[{run_dir.name}] evaluated {endpoint}: test={metrics['test_accuracy']:.4f}; "
          f"best-checkpoint test={metrics['best_checkpoint_test_accuracy']:.4f}", flush=True)
    return metrics


def run_configuration(config, frames, datasets, vocab, output_dir, device, resume=True,
                      overwrite=False, defer_test=False):
    config_id, seed = config["config_id"], config["seed"]
    run_dir = output_dir / "runs" / f"{config_id}_seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    config_path = run_dir / "config.json"
    if config_path.exists():
        existing = json.loads(config_path.read_text())
        if existing != config and not overwrite:
            raise ValueError(f"Configuration mismatch in {run_dir}; use a new output directory "
                             "or --overwrite to replace this run")
        required = ["training_metrics.json", "history.csv", "gradients.csv", "lr_history.csv", "checkpoint.pt",
                    "checkpoint_final.pt"]
        if resume and existing == config and all((run_dir / name).is_file() for name in required):
            metrics = json.loads((run_dir / "training_metrics.json").read_text())
            epoch_files_complete = (not config.get("save_every_epoch", False) or
                                    all((run_dir / f"checkpoint_epoch_{epoch:02d}.pt").is_file()
                                        for epoch in range(1, metrics.get("epochs_trained", 0) + 1)))
            if (metrics.get("training_complete") and metrics.get("config_fingerprint") == hash_json(config)
                    and epoch_files_complete):
                print(f"[{config_id} seed={seed}] training complete, skipping", flush=True)
                if defer_test:
                    return metrics
                return evaluate_trained_run(run_dir, frames[2], device, resume=resume)
    # Remove completion marker before replacing an incomplete or deliberately rerun experiment.
    for filename in ("metrics.json", "training_metrics.json", "predictions.csv",
                     "predictions_best.csv", "predictions_final.csv", "lr_history.csv"):
        stale_path = run_dir / filename
        if stale_path.exists():
            stale_path.unlink()
    # A restarted or explicitly overwritten run must not retain stale snapshots
    # from a different or longer training trajectory.
    for stale_path in run_dir.glob("checkpoint_epoch_*.pt"):
        stale_path.unlink()
    write_json(config_path, config)
    set_seed(seed)
    model_config = {
        "kind": config["kind"], "vocab_size": len(vocab),
        "embedding_dim": config.get("embedding_dim", EMBEDDING_DIM),
        "hidden_size": config["hidden_size"], "dropout": config["dropout"],
        "pooling": config.get("pooling", "last"),
        "trainable_embeddings": config.get("trainable_embeddings", True),
        "num_layers": config.get("num_layers", 1), "fc_layers": config.get("fc_layers", 1),
    }
    model = SentimentRNN(**model_config)
    embedding_source = config.get("embedding_source", "random")
    embedding_metadata = {"source": embedding_source, "dimension": model_config["embedding_dim"],
                          "trainable": model_config["trainable_embeddings"],
                          "freeze_scope": "entire embedding table, including UNK and unmatched random rows"
                                          if not model_config["trainable_embeddings"] else "none"}
    if embedding_source == "glove":
        try:
            from .pretrained import initialize_glove_embeddings
        except ImportError:
            from pretrained import initialize_glove_embeddings
        embedding_metadata.update(initialize_glove_embeddings(
            model, vocab, config["embedding_path"], train_texts=frames[0].text))
        if embedding_metadata["sha256"] != config["embedding_sha256"]:
            raise ValueError("Pretrained source changed after the experiment was configured")
    elif embedding_source != "random":
        raise ValueError("embedding_source must be random or glove")
    initial_encoder_hash = module_hash(model.encoder)
    initial_classifier_hash = module_hash(model.classifier)
    model = model.to(device)
    initial_embedding_hash = hashlib.sha256(
        model.embedding.weight.detach().cpu().numpy().tobytes()).hexdigest()
    learning_rate = config.get("learning_rate", LEARNING_RATE)
    embedding_learning_rate = config.get("embedding_learning_rate", learning_rate)
    optimizer, optimizer_groups = build_optimizer(model, learning_rate, embedding_learning_rate)
    save_every_epoch = config.get("save_every_epoch", False)
    if not isinstance(save_every_epoch, bool):
        raise ValueError("save_every_epoch must be a boolean")
    train_loader = make_loader(datasets[0], BATCH_SIZE, shuffle=True, seed=seed)
    train_eval_loader = make_loader(datasets[0], BATCH_SIZE, seed=seed + 10000)
    val_loader = make_loader(datasets[1], BATCH_SIZE, seed=seed + 20000)
    schedule_parameters = validate_schedule_parameters(
        config.get("lr_scheduler", "none"), config.get("warmup_ratio", .03),
        config.get("min_lr_ratio", .01))
    lr_scheduler = schedule_parameters["lr_scheduler"]
    planned_total_steps = len(train_loader) * config["max_epochs"]
    warmup_steps = (compute_warmup_steps(planned_total_steps, schedule_parameters["warmup_ratio"])
                    if lr_scheduler == "warmup_cosine" else 0)
    # Validate the finite budget before training or writing partial LR logs.
    learning_rate_factor(1, planned_total_steps, **schedule_parameters)
    peak_lrs = [group["lr"] for group in optimizer.param_groups]
    first_optimizer_groups = None
    final_optimizer_groups = None
    counts = parameter_counts(model)
    history = []
    gradient_rows = []
    lr_rows = []
    best_accuracy, best_loss, best_epoch = -1.0, float("inf"), 0
    stale_epochs = 0
    step = 0
    epoch_checkpoint_write_seconds = 0.0
    synchronize(device)
    started = time.perf_counter()
    print(f"[{config_id} seed={seed}] start on {device}; "
          f"{counts['non_embedding_params']:,} non-embedding parameters", flush=True)
    for epoch in range(1, config["max_epochs"] + 1):
        synchronize(device)
        epoch_started = time.perf_counter()
        model.train()
        online_loss_sum = 0.0
        online_penalty_sum = 0.0
        online_objective_sum = 0.0
        online_count = 0
        for input_ids, lengths, labels in train_loader:
            input_ids, labels = input_ids.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(input_ids, lengths)
            bce = nn.functional.binary_cross_entropy_with_logits(logits, labels)
            penalty = regularization_penalty(model, config.get("regularization", "none"),
                                             config.get("reg_lambda", 0.0))
            loss = bce + penalty
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss: {config_id}, seed {seed}, epoch {epoch}")
            loss.backward()
            stats = gradient_stats(model)
            if not np.isfinite(stats["total_norm_pre_clip"]):
                raise RuntimeError(f"Non-finite gradients: {config_id}, seed {seed}, epoch {epoch}")
            step += 1
            gradient_rows.append({"step": step, "epoch": epoch, **stats,
                                  "bce_loss": bce.item(), "regularization_penalty": penalty.item(),
                                  "objective_loss": loss.item()})
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP, error_if_nonfinite=True)
            factor = learning_rate_factor(step, planned_total_steps, **schedule_parameters)
            if lr_scheduler != "none":
                set_optimizer_learning_rates(optimizer, peak_lrs, factor)
            actual_groups = [{**metadata, "learning_rate": group["lr"]}
                             for metadata, group in zip(optimizer_groups, optimizer.param_groups)]
            if first_optimizer_groups is None:
                first_optimizer_groups = actual_groups
            final_optimizer_groups = actual_groups
            group_rates = {metadata["name"]: group["lr"]
                           for metadata, group in zip(optimizer_groups, optimizer.param_groups)}
            lr_rows.append({"step": step, "epoch": epoch, "factor": factor,
                            "embedding_lr": group_rates.get("embedding", group_rates.get("all_trainable")),
                            "encoder_classifier_lr": group_rates.get("encoder_classifier", group_rates.get("all_trainable"))})
            optimizer.step()
            online_loss_sum += bce.item() * labels.numel()
            online_penalty_sum += penalty.item() * labels.numel()
            online_objective_sum += loss.item() * labels.numel()
            online_count += labels.numel()
        # Train and validation curves use the same, final epoch model in eval mode.
        train_metrics = evaluate(model, train_eval_loader, device)
        val_metrics = evaluate(model, val_loader, device)
        synchronize(device)
        epoch_seconds = time.perf_counter() - epoch_started
        row = {
            "epoch": epoch, "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"], "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"], "epoch_seconds": epoch_seconds,
            "online_train_loss": online_loss_sum / online_count,
            "online_train_bce": online_loss_sum / online_count,
            "online_train_penalty": online_penalty_sum / online_count,
            "online_train_objective": online_objective_sum / online_count,
        }
        history.append(row)
        improved = val_metrics["accuracy"] > best_accuracy or (
            val_metrics["accuracy"] == best_accuracy and val_metrics["loss"] < best_loss)
        if improved:
            best_accuracy, best_loss, best_epoch = (val_metrics["accuracy"],
                                                   val_metrics["loss"], epoch)
            stale_epochs = 0
            save_checkpoint(run_dir / "checkpoint.pt", model, model_config, vocab, config,
                            epoch, "best_validation", val_metrics, best_epoch, best_accuracy, best_loss)
        else:
            stale_epochs += 1
        if save_every_epoch:
            checkpoint_started = time.perf_counter()
            save_checkpoint(run_dir / f"checkpoint_epoch_{epoch:02d}.pt", model, model_config,
                            vocab, config, epoch, "epoch", val_metrics,
                            best_epoch, best_accuracy, best_loss)
            epoch_checkpoint_write_seconds += time.perf_counter() - checkpoint_started
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
        pd.DataFrame(gradient_rows).to_csv(run_dir / "gradients.csv", index=False)
        pd.DataFrame(lr_rows).to_csv(run_dir / "lr_history.csv", index=False)
        print(f"[{config_id} seed={seed}] epoch {epoch:02d}: "
              f"train loss={row['train_loss']:.4f} acc={row['train_accuracy']:.4f}; "
              f"val loss={row['val_loss']:.4f} acc={row['val_accuracy']:.4f}; "
              f"{epoch_seconds:.1f}s{' *' if improved else ''}", flush=True)
        if config.get("early_stopping", True) and stale_epochs >= config["patience"]:
            print(f"[{config_id} seed={seed}] early stop; best epoch {best_epoch}", flush=True)
            break
    synchronize(device)
    training_seconds = time.perf_counter() - started
    save_checkpoint(run_dir / "checkpoint_final.pt", model, model_config, vocab, config,
                    epoch, "final_epoch", val_metrics, best_epoch, best_accuracy, best_loss)
    endpoint = config.get("primary_endpoint", "best_checkpoint" if config.get("early_stopping", True)
                          else "final_epoch")
    primary_accuracy = val_metrics["accuracy"] if endpoint == "final_epoch" else best_accuracy
    primary_loss = val_metrics["loss"] if endpoint == "final_epoch" else best_loss
    final_embedding_hash = hashlib.sha256(
        model.embedding.weight.detach().cpu().numpy().tobytes()).hexdigest()
    if not model_config["trainable_embeddings"] and initial_embedding_hash != final_embedding_hash:
        raise RuntimeError("Frozen embedding weights changed during training")
    metrics = {
        "schema_version": SCHEMA_VERSION, "complete": True, "training_complete": True,
        "test_evaluated": False, "config_id": config_id,
        "seed": seed, "kind": config["kind"], "hidden_size": config["hidden_size"],
        "dropout": config["dropout"], "best_epoch": best_epoch,
        "num_layers": model_config["num_layers"], "fc_layers": model_config["fc_layers"],
        "recurrent_dropout": model.encoder.dropout,
        "best_val_accuracy": best_accuracy, "best_val_loss": best_loss,
        "final_epoch": epoch, "final_val_accuracy": val_metrics["accuracy"],
        "final_val_loss": val_metrics["loss"], "val_accuracy": primary_accuracy,
        "val_loss": primary_loss, "primary_endpoint": endpoint,
        "early_stopping": config.get("early_stopping", True),
        "regularization": config.get("regularization", "none"),
        "reg_lambda": config.get("reg_lambda", 0.0),
        "regularization_scope": REGULARIZATION_SCOPE,
        "regularized_params": sum(p.numel() for p in regularized_parameters(model)),
        **final_weight_statistics(model, config.get("regularization", "none"),
                                  config.get("reg_lambda", 0.0)),
        "optimizer_steps": step,
        "learning_rate": learning_rate, "embedding_learning_rate": embedding_learning_rate,
        "optimizer_param_groups": optimizer_groups,
        "optimizer_param_groups_definition": "Peak rates; first/final_optimizer_param_groups record rates actually used",
        **schedule_parameters, "planned_total_steps": planned_total_steps, "warmup_steps": warmup_steps,
        "first_optimizer_param_groups": first_optimizer_groups,
        "final_optimizer_param_groups": final_optimizer_groups,
        "lr_history_rows": len(lr_rows),
        "save_every_epoch": save_every_epoch,
        "epoch_checkpoint_epochs": list(range(1, epoch + 1)) if save_every_epoch else [],
        "epoch_checkpoint_write_seconds": epoch_checkpoint_write_seconds,
        "train_seconds": training_seconds,
        "epoch_seconds_median": statistics.median(row["epoch_seconds"] for row in history),
        "epochs_trained": len(history), "device": str(device),
        "initial_embedding_sha256": initial_embedding_hash,
        "final_embedding_sha256": final_embedding_hash,
        "embedding_unchanged": initial_embedding_hash == final_embedding_hash,
        "initial_encoder_sha256": initial_encoder_hash,
        "initial_classifier_sha256": initial_classifier_hash,
        "embedding_source": embedding_source, "embedding_dim": model_config["embedding_dim"],
        "pooling": model_config["pooling"], "embedding_metadata": embedding_metadata, **counts,
        "run_dir": str(run_dir.resolve()), "config_fingerprint": hash_json(config),
        "train_sha256": config["data_sha256"]["train"],
    }
    write_json(run_dir / "training_metrics.json", metrics)
    print(f"[{config_id} seed={seed}] trained {len(history)} epochs/{step} steps: "
          f"final val={val_metrics['accuracy']:.4f}; best epoch={best_epoch}, "
          f"best val={best_accuracy:.4f}; test {'deferred' if defer_test else 'pending'}", flush=True)
    if defer_test:
        return metrics
    return evaluate_trained_run(run_dir, frames[2], device, resume=False)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", nargs="+", default=None)
    parser.add_argument("--config-file", type=Path, help="JSON map from config id to resolved model/regularization settings")
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--early-stopping", action=argparse.BooleanOptionalAction, default=True,
                        help="legacy default; --no-early-stopping makes the final epoch the primary endpoint")
    parser.add_argument("--device", default="cpu", help="cpu, cuda, cuda:0, or auto")
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "b")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True,
                        help="skip completed runs only when their entire configuration matches")
    parser.add_argument("--overwrite", action="store_true", help="replace runs with differing configurations")
    parser.add_argument("--smoke", action="store_true", help="pipeline check: cap at 2 epochs and use small prefixes")
    parser.add_argument("--smoke-train-size", type=int, default=128)
    parser.add_argument("--smoke-eval-size", type=int, default=64)
    parser.add_argument("--defer-test", action="store_true",
                        help="read only train/validation labels; save training_metrics without test evaluation")
    parser.add_argument("--evaluate-only", action="store_true",
                        help="evaluate existing final/best checkpoints; never construct an optimizer or train")
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.num_threads,
           args.smoke_train_size, args.smoke_eval_size) < 1:
        parser.error("epoch, patience, thread and smoke-size values must be positive")
    if args.seeds and any(seed < 0 or seed >= 2**32 for seed in args.seeds):
        parser.error("seeds must satisfy 0 <= seed < 2**32")
    if args.smoke:
        args.epochs = min(args.epochs, 2)
    # Prevent accidental duplicate runs while preserving the requested ordering.
    args.configs = list(dict.fromkeys(args.configs)) if args.configs else None
    args.seeds = list(dict.fromkeys(args.seeds)) if args.seeds else None
    if args.evaluate_only and args.defer_test:
        parser.error("--evaluate-only and --defer-test describe separate phases")
    return args


def load_configurations(path=None):
    registry = json.loads(Path(path).read_text()) if path else CONFIGS
    if not isinstance(registry, dict) or not registry:
        raise ValueError("Config JSON must be a nonempty object mapping ids to configuration objects")
    normalized = {}
    allowed = {"kind", "hidden_size", "dropout", "regularization", "reg_lambda",
               "embedding_dim", "embedding_source", "embedding_path", "pooling", "trainable_embeddings",
               "embedding_learning_rate", "save_every_epoch", "num_layers", "fc_layers",
               "lr_scheduler", "warmup_ratio", "min_lr_ratio"}
    source_hashes = {}
    for config_id, item in registry.items():
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", config_id):
            raise ValueError(f"Unsafe config id: {config_id!r}")
        if not isinstance(item, dict) or set(item) - allowed:
            raise ValueError(f"{config_id}: expected only {sorted(allowed)}")
        if not {"kind", "hidden_size", "dropout"}.issubset(item):
            raise ValueError(f"{config_id}: kind, hidden_size and dropout are required")
        config = {**item, "regularization": item.get("regularization", "none"),
                  "reg_lambda": float(item.get("reg_lambda", 0.0)),
                  "embedding_dim": item.get("embedding_dim", EMBEDDING_DIM),
                  "embedding_source": item.get("embedding_source", "random"),
                  "pooling": item.get("pooling", "last"),
                  "trainable_embeddings": item.get("trainable_embeddings", True),
                  "embedding_learning_rate": item.get("embedding_learning_rate", LEARNING_RATE),
                  "save_every_epoch": item.get("save_every_epoch", False),
                  "num_layers": item.get("num_layers", 1), "fc_layers": item.get("fc_layers", 1)}
        config.update(validate_schedule_parameters(item.get("lr_scheduler", "none"),
                                                  item.get("warmup_ratio", .03),
                                                  item.get("min_lr_ratio", .01)))
        if config["kind"] not in {"rnn", "lstm"}:
            raise ValueError(f"{config_id}: kind must be rnn or lstm")
        if not isinstance(config["hidden_size"], int) or config["hidden_size"] < 1:
            raise ValueError(f"{config_id}: hidden_size must be a positive integer")
        if (not isinstance(config["num_layers"], int) or isinstance(config["num_layers"], bool)
                or config["num_layers"] < 1):
            raise ValueError(f"{config_id}: num_layers must be a positive integer")
        if (not isinstance(config["fc_layers"], int) or isinstance(config["fc_layers"], bool)
                or config["fc_layers"] not in {1, 2}):
            raise ValueError(f"{config_id}: fc_layers must be 1 or 2")
        if not np.isfinite(config["dropout"]) or not 0 <= config["dropout"] < 1:
            raise ValueError(f"{config_id}: dropout must be finite and satisfy 0 <= p < 1")
        if config["regularization"] not in {"none", "l1", "l2"} or not np.isfinite(config["reg_lambda"]) or config["reg_lambda"] < 0:
            raise ValueError(f"{config_id}: invalid regularization or reg_lambda")
        if config["regularization"] == "none" and config["reg_lambda"] != 0:
            raise ValueError(f"{config_id}: regularization=none requires reg_lambda=0")
        if not isinstance(config["embedding_dim"], int) or isinstance(config["embedding_dim"], bool) or config["embedding_dim"] < 1:
            raise ValueError(f"{config_id}: embedding_dim must be a positive integer")
        if config["pooling"] not in {"last", "mean"}:
            raise ValueError(f"{config_id}: pooling must be last or mean")
        if not isinstance(config["trainable_embeddings"], bool):
            raise ValueError(f"{config_id}: trainable_embeddings must be a boolean")
        rate = config["embedding_learning_rate"]
        if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not np.isfinite(rate) or rate <= 0:
            raise ValueError(f"{config_id}: embedding_learning_rate must be a positive finite number")
        config["embedding_learning_rate"] = float(rate)
        if not isinstance(config["save_every_epoch"], bool):
            raise ValueError(f"{config_id}: save_every_epoch must be a boolean")
        if config["embedding_source"] not in {"random", "glove"}:
            raise ValueError(f"{config_id}: embedding_source must be random or glove")
        if config["embedding_source"] == "glove":
            if not config.get("embedding_path"):
                raise ValueError(f"{config_id}: glove requires embedding_path")
            source_path = Path(config["embedding_path"]).expanduser().resolve()
            if not source_path.is_file():
                raise ValueError(f"{config_id}: pretrained file does not exist: {source_path}")
            config["embedding_path"] = str(source_path)
            if str(source_path) not in source_hashes:
                source_hashes[str(source_path)] = hash_file(source_path)
            config["embedding_sha256"] = source_hashes[str(source_path)]
        elif config.get("embedding_path"):
            raise ValueError(f"{config_id}: random initialization cannot specify embedding_path")
        normalized[config_id] = config
    return normalized


def evaluate_only(args, device):
    """Discover completed training runs; use their saved configs, never CLI training defaults."""
    output_dir = args.output_dir.resolve()
    selected = []
    found = set()
    for training_path in sorted((output_dir / "runs").glob("*/training_metrics.json")):
        run_dir = training_path.parent
        config = json.loads((run_dir / "config.json").read_text())
        if args.configs and config["config_id"] not in args.configs:
            continue
        if args.seeds and config["seed"] not in args.seeds:
            continue
        selected.append(run_dir)
        found.add((config["config_id"], config["seed"]))
    if not selected:
        raise SystemExit(f"No completed training runs selected under {output_dir / 'runs'}")
    if args.configs and args.seeds:
        missing = {(name, seed) for name in args.configs for seed in args.seeds} - found
        if missing:
            raise SystemExit(f"Requested training runs are missing: {sorted(missing)}")
    test_frame = pd.read_csv(DATA_DIR / "test.csv", keep_default_na=False)
    validate_frame(test_frame, "test")
    print(f"Evaluate-only: {len(selected)} saved runs; no optimizer or training", flush=True)
    for run_dir in selected:
        evaluate_trained_run(run_dir, test_frame, device, resume=args.resume)


def main():
    args = parse_args()
    # Required for deterministic CUDA BLAS; CPU is the default for this small dataset.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(args.num_threads)
    selected_device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    device = torch.device(selected_device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but not available")
    if args.evaluate_only:
        evaluate_only(args, device)
        return
    registry = load_configurations(args.config_file)
    args.configs = args.configs or list(registry)
    args.seeds = args.seeds or [42, 43, 44]
    unknown = set(args.configs) - registry.keys()
    if unknown:
        raise SystemExit(f"Unknown configurations in selected config registry: {sorted(unknown)}")
    # Deferred selection never parses test labels (or test text). Hashing its raw
    # bytes establishes provenance without exposing test outcomes to the search.
    frames = [pd.read_csv(DATA_DIR / f"{name}.csv", keep_default_na=False)
              for name in ("train", "validation")]
    if not args.defer_test:
        frames.append(pd.read_csv(DATA_DIR / "test.csv", keep_default_na=False))
    split_names = ["train", "validation", "test"]
    for name, frame in zip(split_names, frames):
        validate_frame(frame, name)
    source_rows = dict(zip(split_names, map(len, frames)))
    if args.smoke:
        frames = [frame.iloc[:args.smoke_train_size if i == 0 else args.smoke_eval_size]
                  .reset_index(drop=True) for i, frame in enumerate(frames)]
    vocab = build_vocab(frames[0].text, min_freq=2, max_vocab=20000)
    datasets = [TextDataset(frame.text, frame.label, vocab, MAX_LENGTH) for frame in frames]
    data_hashes = {name: hash_file(DATA_DIR / f"{name}.csv") for name in split_names}
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    common_config = {
        "schema_version": SCHEMA_VERSION, "embedding_dim": EMBEDDING_DIM,
        "max_length": MAX_LENGTH, "vocab_min_freq": 2, "max_vocab": 20000,
        "vocab_size": len(vocab), "vocab_sha256": hash_json(vocab),
        "batch_size": BATCH_SIZE, "optimizer": "Adam", "learning_rate": LEARNING_RATE,
        "optimizer_weight_decay": 0.0, "regularization_scope": REGULARIZATION_SCOPE,
        "clip_grad_norm": GRAD_CLIP, "max_epochs": args.epochs, "patience": args.patience,
        "early_stopping": args.early_stopping,
        "primary_endpoint": "best_checkpoint" if args.early_stopping else "final_epoch",
        "num_layers": 1, "bidirectional": False, "smoke": args.smoke,
        "smoke_eval_size": args.smoke_eval_size,
        "data_sha256": data_hashes,
        # Test evaluation is operational and never changes the training fingerprint.
        "effective_rows": {"train": len(frames[0]), "validation": len(frames[1])},
        "device": str(device), "num_threads": args.num_threads,
        "code_sha256": {name: hash_file(Path(__file__).with_name(name))
                        for name in (("neural.py", "train_neural.py", "lr_schedule.py") +
                                     (("pretrained.py",) if any(registry[name]["embedding_source"] == "glove"
                                                              for name in args.configs) else ()))},
        "selection": "highest validation accuracy; lowest validation loss breaks exact ties",
    }
    experiment = {
        "schema_version": SCHEMA_VERSION, "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": {**common_config,
                     "tokenizer": "str(text).lower().split()", "padding_id": 0, "unknown_id": 1,
                     "vocabulary_fit_split": "train only", "embedding": "see per-configuration embedding_source and trainable_embeddings",
                     "embedding_dimension_by_configuration": {
                         name: registry[name]["embedding_dim"] for name in args.configs},
                     "num_layers_by_configuration": {
                         name: registry[name]["num_layers"] for name in args.configs},
                     "fc_layers_by_configuration": {
                         name: registry[name]["fc_layers"] for name in args.configs},
                     "num_layers": (registry[args.configs[0]]["num_layers"] if len({
                         registry[name]["num_layers"] for name in args.configs}) == 1 else "per configuration"),
                     "fc_layers": (registry[args.configs[0]]["fc_layers"] if len({
                         registry[name]["fc_layers"] for name in args.configs}) == 1 else "per configuration"),
                     "recurrent_dropout": 0.0,
                     "classifier_definition": "fc_layers=1: Linear(H,1); fc_layers=2: Linear(H,H), ReLU, Linear(H,1)",
                     "embedding_dim": (registry[args.configs[0]]["embedding_dim"] if len({
                         registry[name]["embedding_dim"] for name in args.configs}) == 1 else "per configuration"),
                     "truncation": "retain first 128 tokens; empty sequence becomes UNK",
                     "dropout_location": "last or pooled sentence representation, before classifier",
                     "train_curve": "full training split, eval mode, after every epoch",
                     "online_train_loss": "sample-weighted minibatch loss while training with dropout",
                     "training_objective": "mean BCE + lambda*sum(abs(W)) for L1; mean BCE + lambda/2*sum(W^2) for L2",
                     "curve_loss": "train and validation BCE only, excluding the regularization penalty",
                     "gradient_logging": "total objective gradient before clipping; RMS uses all scalar parameters in each group",
                     "inactive_gradient_group_rms": "zero for a frozen/inactive group with no gradients",
                     "embedding_learning_rate_by_configuration": {
                         name: registry[name]["embedding_learning_rate"] for name in args.configs},
                     "save_every_epoch_by_configuration": {
                         name: registry[name]["save_every_epoch"] for name in args.configs},
                     "lr_schedule_by_configuration": {
                         name: {key: registry[name][key] for key in ("lr_scheduler", "warmup_ratio", "min_lr_ratio")}
                         for name in args.configs},
                     "lr_schedule_step_rule": "Apply the 1-based update factor to each group's fixed peak rate before optimizer.step; log actual rates separately in lr_history.csv",
                     "gradient_limit": "global parameter norms do not prove temporal vanishing gradients",
                     "epoch_timing": "training plus full train/validation evaluation; excludes all checkpoint/CSV writes, including per-epoch snapshots",
                     "train_timing": "epoch loop including evaluation/checkpoint/logging; excludes setup and final test",
                     "batch_order": "dedicated torch.Generator(seed); independent of model RNG",
                     "checkpoint_selection_uses_test": False,
                     "negation_pattern": NEGATION.pattern,
                     "resume": "skip matching completed training even if test is deferred; interrupted runs restart from epoch 1"},
        "test_access": "deferred; test labels and text not parsed" if args.defer_test else "test evaluated after training",
        "configurations": registry, "requested_configs": args.configs, "seeds": args.seeds,
        "data": {"source_rows": source_rows, "sha256": data_hashes,
                 "effective_splits": {name: split_statistics(frame, vocab)
                                      for name, frame in zip(split_names, frames)}},
        "vocab_size": len(vocab), "vocab_sha256": hash_json(vocab),
        "environment": {
            "python": platform.python_version(), "platform": platform.platform(),
            "packages": {name: package_version(name) for name in ("torch", "numpy", "pandas", "scikit-learn")},
            "torch_cuda_version": torch.version.cuda, "device": str(device),
            "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
            "num_threads": torch.get_num_threads(), "deterministic_algorithms": True,
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        },
    }
    write_json(output_dir / "experiment.json", experiment)
    print(f"Dataset rows={common_config['effective_rows']}; vocab={len(vocab):,}; "
          f"runs={len(args.configs) * len(args.seeds)}; output={output_dir}", flush=True)
    print("Model selection uses validation only. Test results are not tuning criteria.", flush=True)
    for config_id in args.configs:
        for seed in args.seeds:
            config = {**common_config, "config_id": config_id, "seed": seed, **registry[config_id]}
            run_configuration(config, frames, datasets, vocab, output_dir, device,
                              resume=args.resume, overwrite=args.overwrite, defer_test=args.defer_test)


if __name__ == "__main__":
    main()
