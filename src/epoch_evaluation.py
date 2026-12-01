"""Validation-only stopping replay and deferred evaluation of saved epochs.

The study runner freezes its validation decisions before calling the evaluator.
This module never trains a model or chooses an epoch from test performance.
"""

import csv
from datetime import datetime, timezone
import json
import math
from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from .data import DATA_DIR
    from .neural import TextDataset, load_checkpoint, make_loader
    from .train_neural import (BATCH_SIZE, EMBEDDING_DIM, MAX_LENGTH, NEGATION,
                               evaluate, hash_file, hash_json, validate_frame,
                               write_json)
except ImportError:
    from data import DATA_DIR
    from neural import TextDataset, load_checkpoint, make_loader
    from train_neural import (BATCH_SIZE, EMBEDDING_DIM, MAX_LENGTH, NEGATION,
                              evaluate, hash_file, hash_json, validate_frame,
                              write_json)


EPOCH_BUDGET = 15


def _validation_row(row, expected_epoch):
    """Read only the three fields allowed to influence stopping."""
    try:
        epoch = float(row["epoch"])
        loss = float(row["val_loss"])
        accuracy = float(row["val_accuracy"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("History requires epoch, val_loss and val_accuracy") from error
    if not math.isfinite(epoch) or epoch != expected_epoch:
        raise ValueError(f"History epochs must be contiguous from 1; expected {expected_epoch}")
    if not math.isfinite(loss) or loss < 0:
        raise ValueError(f"Epoch {expected_epoch}: validation loss must be finite and nonnegative")
    if not math.isfinite(accuracy) or not 0 <= accuracy <= 1:
        raise ValueError(f"Epoch {expected_epoch}: validation accuracy must be finite and in [0, 1]")
    return loss, accuracy


def replay_early_stopping(history, patience=3):
    """Replay strict validation-BCE improvement within the 15-epoch budget.

    Equal loss is a failure to improve, irrespective of validation accuracy.
    The first best-loss epoch wins ties. Once patience expires, later rows are
    neither accessed nor validated. A history must reach that stop or epoch 15;
    an unfinished history cannot establish a complete stopping decision.
    """
    if not isinstance(patience, Integral) or isinstance(patience, bool) or patience < 1:
        raise ValueError("patience must be a positive integer")
    rows = iter(history)
    best_loss = float("inf")
    best_accuracy = None
    best_epoch = None
    stale_epochs = 0
    for epoch in range(1, EPOCH_BUDGET + 1):
        try:
            row = next(rows)
        except StopIteration as error:
            raise ValueError("History ended before the stopping event or epoch 15") from error
        loss, accuracy = _validation_row(row, epoch)
        if loss < best_loss:
            best_loss, best_accuracy, best_epoch = loss, accuracy, epoch
            stale_epochs = 0
        else:
            stale_epochs += 1
        if stale_epochs >= patience or epoch == EPOCH_BUDGET:
            return {"selected_epoch": best_epoch, "stop_epoch": epoch,
                    "best_val_loss": best_loss, "best_val_accuracy": best_accuracy,
                    "stopped_early": epoch < EPOCH_BUDGET}


def _write_csv_atomic(path, rows, columns):
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _expected_model_config(config, vocabulary):
    return {"kind": config["kind"], "vocab_size": len(vocabulary),
            "embedding_dim": config.get("embedding_dim", EMBEDDING_DIM),
            "hidden_size": config["hidden_size"], "dropout": config["dropout"],
            "pooling": config.get("pooling", "last"),
            "trainable_embeddings": config.get("trainable_embeddings", True),
            "num_layers": config.get("num_layers", 1), "fc_layers": config.get("fc_layers", 1)}


def _check_checkpoint(checkpoint, config, epoch, history_row, reference_vocab):
    if checkpoint.get("epoch") != epoch:
        raise ValueError(f"Epoch {epoch}: checkpoint epoch metadata mismatch")
    if checkpoint.get("config") != config:
        raise ValueError(f"Epoch {epoch}: checkpoint configuration mismatch")
    vocabulary = checkpoint.get("vocab")
    if not isinstance(vocabulary, dict) or len(vocabulary) < 2:
        raise ValueError(f"Epoch {epoch}: missing checkpoint vocabulary")
    if vocabulary.get("<pad>") != 0 or vocabulary.get("<unk>") != 1:
        raise ValueError(f"Epoch {epoch}: invalid PAD/UNK vocabulary IDs")
    if sorted(vocabulary.values()) != list(range(len(vocabulary))):
        raise ValueError(f"Epoch {epoch}: noncontiguous vocabulary IDs")
    if reference_vocab is not None and vocabulary != reference_vocab:
        raise ValueError(f"Epoch {epoch}: vocabulary changed across checkpoints")
    if config.get("vocab_size", len(vocabulary)) != len(vocabulary):
        raise ValueError(f"Epoch {epoch}: configured vocabulary size mismatch")
    if config.get("vocab_sha256") and hash_json(vocabulary) != config["vocab_sha256"]:
        raise ValueError(f"Epoch {epoch}: checkpoint vocabulary hash mismatch")
    model_config = {"pooling": "last", "trainable_embeddings": True,
                    "num_layers": 1, "fc_layers": 1,
                    **checkpoint.get("model_config", {})}
    if model_config != _expected_model_config(config, vocabulary):
        raise ValueError(f"Epoch {epoch}: checkpoint model configuration mismatch")
    if checkpoint.get("max_length") != config.get("max_length", MAX_LENGTH):
        raise ValueError(f"Epoch {epoch}: checkpoint maximum length mismatch")
    for field in ("val_loss", "val_accuracy"):
        try:
            saved = float(checkpoint[field])
            recorded = float(history_row[field])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Epoch {epoch}: missing validation metadata") from error
        if not math.isfinite(saved) or not math.isclose(saved, recorded, rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError(f"Epoch {epoch}: checkpoint {field} disagrees with history")
    return vocabulary


def evaluate_epoch_checkpoints(run_dir, test_frame, device):
    """Evaluate every saved epoch only after complete training, preserving order.

    Returns a list of metric dictionaries ordered by epoch. The caller must have
    frozen study selection before invoking this function. Disk CSV provenance
    and the supplied dataframe are both checked, including labels and row order.
    Predictions and a provenance manifest support independent metric auditing.
    """
    run_dir = Path(run_dir)
    config = json.loads((run_dir / "config.json").read_text())
    training = json.loads((run_dir / "training_metrics.json").read_text())
    fingerprint = hash_json(config)
    if training.get("training_complete") is not True or training.get("config_fingerprint") != fingerprint:
        raise ValueError("Incomplete training or mismatched configuration fingerprint")
    epochs = config.get("max_epochs")
    if not isinstance(epochs, int) or isinstance(epochs, bool) or not 1 <= epochs <= EPOCH_BUDGET:
        raise ValueError("max_epochs must be an integer between 1 and 15")
    if training.get("epochs_trained") != epochs or training.get("final_epoch") != epochs:
        raise ValueError("Training did not finish the complete configured epoch budget")
    if training.get("train_sha256") and training["train_sha256"] != config.get("data_sha256", {}).get("train"):
        raise ValueError("Training data provenance disagrees with the configuration")

    expected_test_hash = config.get("data_sha256", {}).get("test")
    test_path = Path(DATA_DIR) / "test.csv"
    if not expected_test_hash or hash_file(test_path) != expected_test_hash:
        raise ValueError("Test CSV does not match the recorded data hash")
    source_frame = pd.read_csv(test_path, keep_default_na=False)
    frame = test_frame.loc[:, ["text", "label"]].copy().reset_index(drop=True)
    validate_frame(frame, "test")
    validate_frame(source_frame, "recorded test CSV")
    if (len(source_frame) != len(frame) or source_frame.text.tolist() != frame.text.tolist()
            or not np.array_equal(source_frame.label.to_numpy(), frame.label.to_numpy())):
        raise ValueError("Supplied test dataframe differs from the recorded CSV or row order")

    history = pd.read_csv(run_dir / "history.csv").to_dict("records")
    if len(history) != epochs:
        raise ValueError("History does not contain the complete configured epoch budget")
    for epoch, row in enumerate(history, 1):
        _validation_row(row, epoch)
    paths = [run_dir / f"checkpoint_epoch_{epoch:02d}.pt" for epoch in range(1, epochs + 1)]
    missing = [path.name for path in paths if not path.is_file()]
    if missing:
        raise ValueError(f"Missing per-epoch checkpoints: {', '.join(missing)}")

    labels = frame.label.to_numpy(dtype=int)
    negation = frame.text.map(lambda text: bool(NEGATION.search(str(text)))).to_numpy()
    negation_n = int(negation.sum())
    metric_rows, prediction_rows, checkpoint_sources = [], [], []
    reference_vocab = None
    for epoch, (path, history_row) in enumerate(zip(paths, history), 1):
        checkpoint_hash = hash_file(path)
        model, checkpoint = load_checkpoint(path, device)
        vocabulary = _check_checkpoint(checkpoint, config, epoch, history_row, reference_vocab)
        reference_vocab = vocabulary
        dataset = TextDataset(frame.text, frame.label, vocabulary, checkpoint["max_length"])
        loader = make_loader(dataset, batch_size=config.get("batch_size", BATCH_SIZE),
                             shuffle=False, seed=config["seed"] + 30000)
        evaluated = evaluate(model, loader, device)
        probabilities = np.asarray(evaluated["probabilities"], dtype=float)
        if probabilities.shape != (len(frame),) or not np.isfinite(probabilities).all():
            raise ValueError(f"Epoch {epoch}: invalid prediction count or nonfinite probabilities")
        if np.any((probabilities < 0) | (probabilities > 1)):
            raise ValueError(f"Epoch {epoch}: probabilities outside [0, 1]")
        predictions = (probabilities >= .5).astype(int)
        correct = predictions == labels
        accuracy = float(correct.mean())
        loss = float(evaluated["loss"])
        if not math.isfinite(loss) or not math.isclose(accuracy, float(evaluated["accuracy"]), abs_tol=1e-12):
            raise ValueError(f"Epoch {epoch}: prediction audit disagrees with evaluation metrics")
        metric_rows.append({"epoch": epoch, "test_loss": loss, "test_accuracy": accuracy,
                            "test_negation_accuracy": float(correct[negation].mean()) if negation_n else None,
                            "test_no_negation_accuracy": float(correct[~negation].mean()) if negation_n < len(frame) else None,
                            "n": len(frame), "test_negation_n": negation_n,
                            "test_no_negation_n": len(frame) - negation_n})
        prediction_rows.extend({"epoch": epoch, "row_id": row_id, "label": int(label),
                                "pred": int(pred), "prob_positive": float(probability)}
                               for row_id, (label, pred, probability) in
                               enumerate(zip(labels, predictions, probabilities)))
        if hash_file(path) != checkpoint_hash:
            raise ValueError(f"Epoch {epoch}: checkpoint file changed during evaluation")
        checkpoint_sources.append({"epoch": epoch, "filename": path.name,
                                   "sha256": checkpoint_hash,
                                   "model_config_sha256": hash_json(checkpoint["model_config"]),
                                   "vocab_sha256": hash_json(vocabulary)})
        del model
    if hash_file(test_path) != expected_test_hash:
        raise ValueError("Test CSV changed during epoch evaluation")
    _write_csv_atomic(run_dir / "epoch_test_metrics.csv", metric_rows,
                      list(metric_rows[0]))
    _write_csv_atomic(run_dir / "epoch_predictions.csv", prediction_rows,
                      ["epoch", "row_id", "label", "pred", "prob_positive"])
    write_json(run_dir / "epoch_test_evaluation.json", {
        "schema_version": 1, "complete": True, "config_fingerprint": fingerprint,
        "test_source_path": str(test_path.resolve()), "test_csv_sha256": expected_test_hash,
        "test_frame_sha256": hash_json(frame.to_dict("records")), "test_rows": len(frame),
        "epochs_evaluated": epochs, "evaluation_device": str(device),
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "prediction_rule": "prob_positive >= 0.5", "row_id": "zero-based original test CSV order",
        "checkpoint_selection_uses_test": False, "checkpoints": checkpoint_sources,
        "metrics_sha256": hash_file(run_dir / "epoch_test_metrics.csv"),
        "predictions_sha256": hash_file(run_dir / "epoch_predictions.csv"),
    })
    return metric_rows
