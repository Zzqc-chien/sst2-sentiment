"""Small correctness checks for sequence handling and diagnostic validity.

Run from the repository root: python -m unittest discover -s tests -v
"""

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gradient_probe import manual_unroll, sentence_gradients
from neural import (PAD_ID, UNK_ID, SentimentRNN, TextDataset, build_vocab,
                    encode_text, make_loader)


class PreprocessingTests(unittest.TestCase):
    def test_vocabulary_has_no_heldout_leakage_and_respects_cap(self):
        train = ["Good movie", "good acting"]
        vocab = build_vocab(train, min_freq=1, max_vocab=4)
        self.assertEqual(len(vocab), 4)
        self.assertEqual(vocab["<pad>"], PAD_ID)
        self.assertEqual(vocab["<unk>"], UNK_ID)
        self.assertNotIn("heldout", vocab)
        encoded = encode_text("GOOD heldout", vocab, 128)
        self.assertEqual(encoded, [vocab["good"], UNK_ID])
        self.assertEqual(len(build_vocab(train, min_freq=1, max_vocab=2)), 2)
        self.assertEqual(encode_text("", vocab, 128), [UNK_ID])
        self.assertEqual(len(encode_text("good good good", vocab, 2)), 2)

    def test_loader_preserves_evaluation_order_and_true_lengths(self):
        texts = ["a b c", "b", "a b"]
        vocab = build_vocab(texts, min_freq=1)
        loader = make_loader(TextDataset(texts, [1, 0, 1], vocab), batch_size=3, shuffle=False)
        ids, lengths, labels = next(iter(loader))
        self.assertEqual(lengths.tolist(), [3, 1, 2])
        self.assertEqual(labels.tolist(), [1, 0, 1])
        self.assertEqual(ids[1].tolist(), [vocab["b"], PAD_ID, PAD_ID])

    def test_shuffle_order_is_independent_of_global_rng(self):
        texts = ["a"] * 10
        dataset = TextDataset(texts, range(10), build_vocab(texts))
        first = next(iter(make_loader(dataset, batch_size=10, shuffle=True, seed=42)))[2]
        torch.rand(1000)
        second = next(iter(make_loader(dataset, batch_size=10, shuffle=True, seed=42)))[2]
        torch.testing.assert_close(first, second)


class SequenceModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        torch.set_num_threads(1)

    def test_padding_and_batch_order_do_not_change_sentence_predictions(self):
        for kind in ("rnn", "lstm"):
            with self.subTest(kind=kind):
                model = SentimentRNN(kind, vocab_size=20, embedding_dim=8, hidden_size=9).eval()
                # Deliberately unsorted lengths exercise packed-state reordering.
                inputs = torch.tensor([[2, 3, 0, 0], [4, 5, 6, 7], [8, 0, 0, 0]])
                lengths = torch.tensor([2, 4, 1])
                with torch.no_grad():
                    batched = model(inputs, lengths)
                    separate = torch.cat([model(inputs[i:i + 1, :length], torch.tensor([length]))
                                          for i, length in enumerate(lengths.tolist())])
                    extra_padding = torch.nn.functional.pad(inputs, (0, 5))
                    padded = model(extra_padding, lengths)
                torch.testing.assert_close(batched, separate, rtol=1e-5, atol=1e-6)
                torch.testing.assert_close(batched, padded, rtol=1e-5, atol=1e-6)

    def test_manual_unroll_matches_trained_path_and_parameter_gradients(self):
        ids = torch.tensor([2, 5, 7, 3, 8])
        for kind in ("rnn", "lstm"):
            with self.subTest(kind=kind):
                model = SentimentRNN(kind, vocab_size=12, embedding_dim=5, hidden_size=7).eval()
                packed_logit = model(ids.unsqueeze(0), torch.tensor([len(ids)])).reshape(())
                manual_logit, _, _ = manual_unroll(model, ids)
                torch.testing.assert_close(packed_logit, manual_logit, rtol=1e-5, atol=1e-6)
                parameters = (model.encoder.weight_ih_l0, model.encoder.weight_hh_l0)
                packed_grads = torch.autograd.grad(packed_logit, parameters)
                manual_grads = torch.autograd.grad(manual_logit, parameters)
                for actual, expected in zip(manual_grads, packed_grads):
                    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-6)

    def test_temporal_probe_has_earlier_gradients_and_final_normalization(self):
        for kind in ("rnn", "lstm"):
            with self.subTest(kind=kind):
                model = SentimentRNN(kind, vocab_size=12, embedding_dim=5, hidden_size=7).eval()
                values, meta = sentence_gradients(model, torch.tensor([2, 3, 4, 5]), 1)
                self.assertEqual([row["distance_to_end"] for row in values], [3, 2, 1, 0])
                self.assertGreater(values[0]["hidden_gradient_norm"], 0)
                self.assertAlmostEqual(values[-1]["hidden_gradient_relative"], 1)
                self.assertLess(meta["forward_absolute_error"], 1e-5)
                if kind == "lstm":
                    self.assertGreater(values[0]["cell_gradient_norm"], 0)
                    self.assertAlmostEqual(values[-1]["cell_gradient_relative"], 1)

    def test_double_precision_diagnostic_matches_long_unroll_strictly(self):
        # Stored float32 values are promoted without retraining or rounding.
        ids = torch.tensor(([2, 3, 4, 5, 6, 7, 8] * 11)[:73])
        for kind in ("rnn", "lstm"):
            with self.subTest(kind=kind):
                model = SentimentRNN(kind, vocab_size=12, embedding_dim=5, hidden_size=7).eval()
                original_weight = model.encoder.weight_ih_l0.detach().clone()
                model.double()
                torch.testing.assert_close(model.encoder.weight_ih_l0, original_weight.double(),
                                           atol=0, rtol=0)
                values, meta = sentence_gradients(model, ids, 1)
                self.assertEqual(len(values), len(ids))
                self.assertEqual(meta["equivalence_atol"], 1e-9)
                self.assertEqual(meta["equivalence_rtol"], 1e-8)
                self.assertLess(meta["forward_absolute_error"], 1e-12)
                self.assertAlmostEqual(values[-1]["hidden_gradient_relative"], 1)

    def test_parameter_matching_excludes_shared_embedding(self):
        lstm = SentimentRNN("lstm", vocab_size=20, embedding_dim=128, hidden_size=128)
        rnn = SentimentRNN("rnn", vocab_size=20, embedding_dim=128, hidden_size=304)
        def non_embedding_count(model):
            return sum(p.numel() for name, p in model.named_parameters() if not name.startswith("embedding."))
        self.assertEqual(non_embedding_count(lstm), 132225)
        self.assertEqual(non_embedding_count(rnn), 132241)
        relative_difference = abs(non_embedding_count(rnn) - non_embedding_count(lstm)) / non_embedding_count(lstm)
        self.assertLess(relative_difference, .001)


if __name__ == "__main__":
    unittest.main()
