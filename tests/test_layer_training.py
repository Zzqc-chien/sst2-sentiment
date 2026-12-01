"""Architecture-depth correctness and compatibility with the original model."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import pandas as pd
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import epoch_evaluation
from neural import SentimentRNN, TextDataset, build_vocab, load_checkpoint
import train_neural


class OriginalSentimentModel(nn.Module):
    """Independent copy of the original one-layer constructor and forward."""
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.embedding = nn.Embedding(12, 5, padding_idx=0)
        encoder = nn.LSTM if kind == "lstm" else nn.RNN
        self.encoder = encoder(5, 7, num_layers=1, batch_first=True, bidirectional=False)
        self.dropout = nn.Dropout(.5)
        self.classifier = nn.Linear(7, 1)

    def forward(self, ids, lengths):
        packed = pack_padded_sequence(self.embedding(ids), lengths.cpu(),
                                      batch_first=True, enforce_sorted=False)
        _, state = self.encoder(packed)
        hidden = state[0] if self.kind == "lstm" else state
        return self.classifier(self.dropout(hidden[-1])).squeeze(-1)


class LayerModelTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_default_model_preserves_original_state_rng_and_training_trajectory(self):
        ids = torch.tensor([[2, 3, 0], [4, 5, 6]])
        lengths = torch.tensor([2, 3])
        labels = torch.tensor([0., 1.])
        for kind in ("rnn", "lstm"):
            with self.subTest(kind=kind):
                torch.manual_seed(42)
                original = OriginalSentimentModel(kind)
                initial_rng = torch.get_rng_state().clone()
                torch.manual_seed(42)
                current = SentimentRNN(kind, 12, embedding_dim=5, hidden_size=7, dropout=.5)
                torch.testing.assert_close(torch.get_rng_state(), initial_rng, rtol=0, atol=0)
                self.assertEqual(original.state_dict().keys(), current.state_dict().keys())
                for name, values in original.state_dict().items():
                    torch.testing.assert_close(values, current.state_dict()[name], rtol=0, atol=0)
                for model in (original, current):
                    torch.set_rng_state(initial_rng)
                    optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=0)
                    for _ in range(3):
                        optimizer.zero_grad(set_to_none=True)
                        nn.functional.binary_cross_entropy_with_logits(model(ids, lengths), labels).backward()
                        optimizer.step()
                    model.final_rng = torch.get_rng_state().clone()
                torch.testing.assert_close(original.final_rng, current.final_rng, rtol=0, atol=0)
                for name, values in original.state_dict().items():
                    torch.testing.assert_close(values, current.state_dict()[name], rtol=0, atol=0)

    def test_two_layer_encoders_and_classifiers_match_unpadded_forward_and_gradients(self):
        ids = torch.tensor([[2, 3, 11, 11], [4, 5, 6, 7], [8, 11, 11, 11]])
        lengths = torch.tensor([2, 4, 1])
        for kind in ("rnn", "lstm"):
            for fc_layers in (1, 2):
                for pooling in ("last", "mean"):
                    with self.subTest(kind=kind, fc_layers=fc_layers, pooling=pooling):
                        torch.manual_seed(17)
                        model = SentimentRNN(kind, 12, embedding_dim=5, hidden_size=7, dropout=.5,
                                             num_layers=2, fc_layers=fc_layers, pooling=pooling).eval()
                        self.assertEqual(model.encoder.dropout, 0)
                        actual = model(ids, lengths)
                        expected = []
                        for index, length in enumerate(lengths.tolist()):
                            outputs, state = model.encoder(model.embedding(ids[index:index + 1, :length]))
                            hidden = state[0] if kind == "lstm" else state
                            sentence = hidden[-1] if pooling == "last" else outputs.mean(dim=1)
                            expected.append(model.classifier(sentence).squeeze(-1))
                        expected = torch.cat(expected)
                        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
                        parameters = tuple(model.parameters())
                        actual_gradients = torch.autograd.grad(actual.sum(), parameters)
                        reference_gradients = torch.autograd.grad(expected.sum(), parameters)
                        for actual_gradient, reference in zip(actual_gradients, reference_gradients):
                            self.assertTrue(torch.isfinite(actual_gradient).all())
                            torch.testing.assert_close(actual_gradient, reference, rtol=1e-4, atol=1e-6)
                        torch.testing.assert_close(actual_gradients[0][11], torch.zeros(5), rtol=0, atol=0)
                        with torch.no_grad():
                            padded = nn.functional.pad(ids, (0, 5), value=11)
                            torch.testing.assert_close(model(padded, lengths), actual, rtol=0, atol=0)

    def test_exact_2x2_parameter_counts_and_classifier_structure(self):
        expected = {(1, 1): (220289, 2362889), (1, 2): (236801, 2379401),
                    (2, 1): (352385, 2494985), (2, 2): (368897, 2511497)}
        for (recurrent_layers, fc_layers), (non_embedding, total) in expected.items():
            with self.subTest(num_layers=recurrent_layers, fc_layers=fc_layers):
                model = SentimentRNN("lstm", 7142, embedding_dim=300, hidden_size=128,
                                     num_layers=recurrent_layers, fc_layers=fc_layers)
                counts = train_neural.parameter_counts(model)
                self.assertEqual(counts["embedding_params"], 2142600)
                self.assertEqual(counts["non_embedding_params"], non_embedding)
                self.assertEqual(counts["total_params"], total)
                self.assertEqual(model.encoder.num_layers, recurrent_layers)
                if fc_layers == 1:
                    self.assertIsInstance(model.classifier, nn.Linear)
                else:
                    self.assertEqual([type(module) for module in model.classifier], [nn.Linear, nn.ReLU, nn.Linear])
                    self.assertEqual(model.classifier[0].in_features, 128)
                    self.assertEqual(model.classifier[0].out_features, 128)
                    self.assertEqual(model.classifier[2].out_features, 1)

    def test_nested_classifier_weights_are_included_in_regularization_without_biases(self):
        model = SentimentRNN("lstm", 12, embedding_dim=5, hidden_size=7,
                             num_layers=2, fc_layers=2)
        expected = [parameter for name, parameter in model.named_parameters()
                    if not name.startswith("embedding.") and parameter.ndim == 2]
        actual = train_neural.regularized_parameters(model)
        self.assertEqual([id(parameter) for parameter in actual], [id(parameter) for parameter in expected])
        penalty = train_neural.regularization_penalty(model, "l2", .1)
        penalty.backward()
        for name, parameter in model.named_parameters():
            if not name.startswith("embedding.") and parameter.ndim == 2:
                torch.testing.assert_close(parameter.grad, .1 * parameter.detach())
            else:
                self.assertIsNone(parameter.grad)

    def test_checkpoints_default_to_one_layer_and_reload_new_architectures(self):
        ids = torch.tensor([[2, 3, 4]])
        lengths = torch.tensor([3])
        with tempfile.TemporaryDirectory() as folder:
            for layers, fc_layers in ((1, 1), (1, 2), (2, 1), (2, 2)):
                with self.subTest(num_layers=layers, fc_layers=fc_layers):
                    config = {"kind": "lstm", "vocab_size": 12, "embedding_dim": 5,
                              "hidden_size": 7, "dropout": .5}
                    if (layers, fc_layers) != (1, 1):
                        config.update(num_layers=layers, fc_layers=fc_layers)
                    model = SentimentRNN(**config).eval()
                    path = Path(folder) / "model.pt"
                    torch.save({"model_config": config, "state_dict": model.state_dict()}, path)
                    loaded, _ = load_checkpoint(path)
                    self.assertEqual((loaded.num_layers, loaded.fc_layers), (layers, fc_layers))
                    with torch.no_grad():
                        torch.testing.assert_close(loaded(ids, lengths), model(ids, lengths), rtol=0, atol=0)

    def test_invalid_layer_values_are_rejected_by_model_and_config(self):
        invalid = {"num_layers": [0, -1, True, 1.5, "2", None],
                   "fc_layers": [0, 3, True, 1.5, "2", None]}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "configs.json"
            for field, values in invalid.items():
                for value in values:
                    with self.subTest(field=field, value=value):
                        with self.assertRaisesRegex(ValueError, field):
                            SentimentRNN("lstm", 12, **{field: value})
                        path.write_text(json.dumps({"tiny": {"kind": "lstm", "hidden_size": 7,
                                                             "dropout": .5, field: value}}))
                        with self.assertRaisesRegex(ValueError, field):
                            train_neural.load_configurations(path)


class LayerTrainingTests(unittest.TestCase):
    def test_training_propagates_depth_to_epoch_checkpoints_and_evaluation(self):
        torch.set_num_threads(1)
        train = pd.DataFrame({"text": ["good movie", "bad movie", "good plot", "bad plot"],
                              "label": [1, 0, 1, 0]})
        validation = pd.DataFrame({"text": ["good movie", "bad plot"], "label": [1, 0]})
        vocab = build_vocab(train.text, min_freq=1)
        datasets = [TextDataset(frame.text, frame.label, vocab) for frame in (train, validation)]
        config = {"config_id": "tiny_depth", "seed": 42, "kind": "lstm", "hidden_size": 7,
                  "embedding_dim": 5, "dropout": .5, "num_layers": 2, "fc_layers": 2,
                  "max_epochs": 2, "patience": 3, "early_stopping": False,
                  "primary_endpoint": "final_epoch", "save_every_epoch": True,
                  "embedding_learning_rate": .0003, "learning_rate": .001,
                  "data_sha256": {"train": "synthetic", "validation": "synthetic", "test": None}}
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            output = Path(folder)
            metrics = train_neural.run_configuration(
                config, [train, validation], datasets, vocab, output, torch.device("cpu"),
                resume=False, defer_test=True)
            self.assertEqual((metrics["num_layers"], metrics["fc_layers"]), (2, 2))
            self.assertEqual(metrics["recurrent_dropout"], 0)
            run_dir = output / "runs/tiny_depth_seed42"
            history = pd.read_csv(run_dir / "history.csv").to_dict("records")
            for epoch in (1, 2):
                checkpoint = torch.load(run_dir / f"checkpoint_epoch_{epoch:02d}.pt", weights_only=True)
                self.assertEqual(checkpoint["model_config"]["num_layers"], 2)
                self.assertEqual(checkpoint["model_config"]["fc_layers"], 2)
                self.assertEqual(epoch_evaluation._check_checkpoint(
                    checkpoint, config, epoch, history[epoch - 1], vocab), vocab)
                checkpoint["model_config"]["fc_layers"] = 1
                with self.assertRaisesRegex(ValueError, "model configuration"):
                    epoch_evaluation._check_checkpoint(checkpoint, config, epoch, history[epoch - 1], vocab)


if __name__ == "__main__":
    unittest.main()
