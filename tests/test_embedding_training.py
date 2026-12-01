"""Integration checks for matched pretrained/pooling comparisons on synthetic data."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from neural import TextDataset, build_vocab
import train_neural


class EmbeddingTrainingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_source_content_is_part_of_resolved_configuration(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            vectors = root / "tiny.txt"
            vectors.write_text("good 1 2 3\n")
            configs = root / "configs.json"
            configs.write_text(json.dumps({"tiny": {
                "kind": "lstm", "hidden_size": 4, "dropout": .2, "embedding_dim": 3,
                "pooling": "mean", "embedding_source": "glove", "embedding_path": str(vectors)}}))
            first = train_neural.load_configurations(configs)["tiny"]
            self.assertEqual(first["embedding_dim"], 3)
            self.assertEqual(first["pooling"], "mean")
            vectors.write_text("good 3 2 1\n")
            second = train_neural.load_configurations(configs)["tiny"]
            self.assertNotEqual(first["embedding_sha256"], second["embedding_sha256"])

    def test_all_four_conditions_share_encoder_and_classifier_initialization(self):
        train = pd.DataFrame({"text": ["good movie", "bad film", "good", "bad movie"],
                              "label": [1, 0, 1, 0]})
        validation = pd.DataFrame({"text": ["good film", "bad"], "label": [1, 0]})
        vocab = build_vocab(train.text, min_freq=1)
        datasets = [TextDataset(frame.text, frame.label, vocab) for frame in (train, validation)]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            vectors = root / "tiny.txt"
            vectors.write_text("good .1 .2 .3\nbad -.1 -.2 -.3\n")
            runs = {}
            for source in ("random", "glove"):
                for pooling in ("last", "mean"):
                    config = {"config_id": f"{source}_{pooling}", "seed": 42, "kind": "lstm",
                              "hidden_size": 4, "dropout": .2, "embedding_dim": 3,
                              "embedding_source": source, "pooling": pooling,
                              "max_epochs": 1, "patience": 1, "early_stopping": False,
                              "primary_endpoint": "final_epoch", "regularization": "none",
                              "reg_lambda": 0.0, "data_sha256": {"train": "synthetic",
                              "validation": "synthetic", "test": None}}
                    if source == "glove":
                        config.update(embedding_path=str(vectors), embedding_sha256=train_neural.hash_file(vectors))
                    metrics = train_neural.run_configuration(
                        config, [train, validation], datasets, vocab, root,
                        torch.device("cpu"), resume=False, defer_test=True)
                    runs[source, pooling] = metrics
                    checkpoint = torch.load(root / "runs" / f"{source}_{pooling}_seed42" /
                                            "checkpoint_final.pt", weights_only=False)
                    self.assertEqual(checkpoint["model_config"]["embedding_dim"], 3)
                    self.assertEqual(checkpoint["model_config"]["pooling"], pooling)
                    self.assertEqual(checkpoint["state_dict"]["encoder.weight_ih_l0"].shape, (16, 3))
                    self.assertFalse(metrics["test_evaluated"])
            for field in ("initial_encoder_sha256", "initial_classifier_sha256"):
                self.assertEqual(len({run[field] for run in runs.values()}), 1)
            for source in ("random", "glove"):
                self.assertEqual(runs[source, "last"]["initial_embedding_sha256"],
                                 runs[source, "mean"]["initial_embedding_sha256"])
            self.assertNotEqual(runs["random", "last"]["initial_embedding_sha256"],
                                runs["glove", "last"]["initial_embedding_sha256"])

    def test_frozen_training_logs_zero_embedding_gradients_and_preserves_weights(self):
        train = pd.DataFrame({"text": ["good movie", "bad film", "good", "bad movie"],
                              "label": [1, 0, 1, 0]})
        validation = pd.DataFrame({"text": ["good film", "bad"], "label": [1, 0]})
        vocab = build_vocab(train.text, min_freq=1)
        datasets = [TextDataset(frame.text, frame.label, vocab) for frame in (train, validation)]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            vectors = root / "tiny.txt"
            vectors.write_text("good .1 .2 .3\nbad -.1 -.2 -.3\n")
            metrics = {}
            for trainable in (True, False):
                config = {"config_id": f"trainable_{trainable}", "seed": 42, "kind": "lstm",
                          "hidden_size": 4, "dropout": .2, "embedding_dim": 3,
                          "embedding_source": "glove", "embedding_path": str(vectors),
                          "embedding_sha256": train_neural.hash_file(vectors),
                          "trainable_embeddings": trainable, "pooling": "last",
                          "max_epochs": 2, "patience": 1, "early_stopping": False,
                          "primary_endpoint": "final_epoch", "regularization": "none",
                          "reg_lambda": 0.0, "data_sha256": {"train": "synthetic",
                          "validation": "synthetic", "test": None}}
                result = train_neural.run_configuration(config, [train, validation], datasets, vocab,
                                                       root, torch.device("cpu"), resume=False, defer_test=True)
                metrics[trainable] = result
                run_dir = root / "runs" / f"trainable_{trainable}_seed42"
                gradients = pd.read_csv(run_dir / "gradients.csv")
                self.assertTrue(gradients.total_norm_pre_clip.gt(0).all())
                if trainable:
                    self.assertTrue(gradients.embedding_rms.gt(0).all())
                    self.assertFalse(result["embedding_unchanged"])
                else:
                    self.assertTrue(gradients.embedding_rms.eq(0).all())
                    self.assertTrue(result["embedding_unchanged"])
                    self.assertEqual(result["initial_embedding_sha256"], result["final_embedding_sha256"])
                    self.assertEqual(result["embedding_trainable_params"], 0)
                    self.assertEqual(result["trainable_params"], result["non_embedding_params"])
                    model, _ = train_neural.load_checkpoint(run_dir / "checkpoint_final.pt")
                    self.assertFalse(model.embedding.weight.requires_grad)
            for field in ("initial_embedding_sha256", "initial_encoder_sha256", "initial_classifier_sha256"):
                self.assertEqual(metrics[True][field], metrics[False][field])
            self.assertEqual(metrics[True]["trainable_params"] - metrics[False]["trainable_params"],
                             len(vocab) * 3)


if __name__ == "__main__":
    unittest.main()
