"""Correctness checks for pretrained initialization and source validation."""

import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from neural import SentimentRNN
from pretrained import initialize_glove_embeddings, load_glove_vectors


class PretrainedEmbeddingTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "vectors.txt"

    def test_alignment_preserves_unmatched_weights_other_parameters_and_rng(self):
        self.path.write_text("good 0.1 0.2 0.3\nbad -0.2 -0.1 0.4\nelsewhere 0 0 1\n")
        vocab = {"<pad>": 0, "<unk>": 1, "bad": 2, "unknown": 3, "good": 4}
        torch.manual_seed(42)
        model = SentimentRNN("lstm", len(vocab), embedding_dim=3, hidden_size=4)
        before = {name: value.detach().clone() for name, value in model.named_parameters()}
        rng = torch.get_rng_state().clone()
        metadata = initialize_glove_embeddings(model, vocab, self.path,
                                              ["Good good unknown bad", "discarded"])
        torch.testing.assert_close(model.embedding.weight[4], torch.tensor([.1, .2, .3]))
        torch.testing.assert_close(model.embedding.weight[2], torch.tensor([-.2, -.1, .4]))
        torch.testing.assert_close(model.embedding.weight[0], torch.zeros(3))
        for index in (1, 3):
            torch.testing.assert_close(model.embedding.weight[index], before["embedding.weight"][index])
        for name, value in model.named_parameters():
            if name != "embedding.weight":
                torch.testing.assert_close(value, before[name], rtol=0, atol=0)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(metadata["matched_lexical_types"], 2)
        self.assertEqual(metadata["task_lexical_types"], 3)
        self.assertEqual(metadata["train_matched_token_occurrences"], 3)
        self.assertEqual(metadata["train_token_occurrences"], 5)
        self.assertEqual(metadata["train_retained_token_occurrences"], 4)
        self.assertEqual(metadata["source_sha256"], hashlib.sha256(self.path.read_bytes()).hexdigest())

    def test_rejects_wrong_dimension_nonfinite_and_non_numeric_even_if_unmatched(self):
        for contents in ("good 1 2\n", "unmatched 1 nan 3\n", "unmatched 1 nope 3\n"):
            with self.subTest(contents=contents):
                self.path.write_text(contents)
                with self.assertRaises(ValueError):
                    load_glove_vectors(self.path, {"good"}, 3)

    def test_rejects_duplicate_matched_tokens_and_empty_source(self):
        for contents in ("good 1 2 3\ngood 3 2 1\n", "\n"):
            with self.subTest(contents=contents):
                self.path.write_text(contents)
                with self.assertRaises(ValueError):
                    load_glove_vectors(self.path, {"good"}, 3)


if __name__ == "__main__":
    unittest.main()
