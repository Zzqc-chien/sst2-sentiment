"""Shared, padding-aware RNN/LSTM models and train-only text preprocessing."""

from collections import Counter
from functools import partial
from pathlib import Path

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence
from torch.utils.data import DataLoader, Dataset


PAD_ID = 0
UNK_ID = 1


def tokenize(text):
    """Preserve the dataset's existing token boundaries; lowercase only."""
    return str(text).lower().split()


def build_vocab(traintexts, min_freq=2, max_vocab=20000):
    """Fit a deterministic vocabulary on training texts only (cap includes specials)."""
    if min_freq < 1 or max_vocab < 2:
        raise ValueError("min_freq must be positive and max_vocab must be >= 2")
    counts = Counter(token for text in traintexts for token in tokenize(text))
    ordered = sorted(counts, key=lambda token: (-counts[token], token))
    vocab = {"<pad>": PAD_ID, "<unk>": UNK_ID}
    for token in ordered:
        if len(vocab) >= max_vocab:
            break
        if counts[token] >= min_freq and token not in vocab:
            vocab[token] = len(vocab)
    return vocab


def encode_text(text, vocab, max_length):
    """Keep the first max_length tokens; represent an empty sentence by UNK."""
    if max_length < 1:
        raise ValueError("max_length must be positive")
    return [vocab.get(token, UNK_ID) for token in tokenize(text)[:max_length]] or [UNK_ID]


class TextDataset(Dataset):
    def __init__(self, texts, labels, vocab, max_length=128):
        self.encoded = [torch.tensor(encode_text(text, vocab, max_length), dtype=torch.long)
                        for text in texts]
        self.labels = torch.tensor(list(labels), dtype=torch.float32)
        if len(self.encoded) != len(self.labels):
            raise ValueError("texts and labels must have the same length")

    def __len__(self):
        return len(self.encoded)

    def __getitem__(self, index):
        return self.encoded[index], self.labels[index]


def collate_batch(batch, padding_value=PAD_ID):
    sequences, labels = zip(*batch)
    lengths = torch.tensor([len(sequence) for sequence in sequences], dtype=torch.long)
    input_ids = pad_sequence(sequences, batch_first=True, padding_value=padding_value)
    return input_ids, lengths, torch.stack(labels)


def make_loader(dataset, batch_size=64, shuffle=False, seed=42):
    """Own generator keeps batch order independent of model/dropout RNG use."""
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0,
                      collate_fn=partial(collate_batch, padding_value=PAD_ID),
                      generator=generator)


class SentimentRNN(nn.Module):
    def __init__(self, kind, vocab_size, embedding_dim=128, hidden_size=128, dropout=0.0):
        super().__init__()
        kind = kind.lower()
        if kind not in {"rnn", "lstm"}:
            raise ValueError("kind must be 'rnn' or 'lstm'")
        self.kind = kind
        # Embedding is constructed first: a reset seed gives all configurations
        # identical initial embeddings, independent of the recurrent architecture.
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=PAD_ID)
        encoder_class = nn.RNN if kind == "rnn" else nn.LSTM
        self.encoder = encoder_class(embedding_dim, hidden_size, num_layers=1,
                                     batch_first=True, bidirectional=False)
        # Explicit output dropout works for a single recurrent layer.
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, 1)

    def forward(self, input_ids, lengths):
        embeddings = self.embedding(input_ids)
        packed = pack_padded_sequence(embeddings, lengths.detach().cpu(),
                                      batch_first=True, enforce_sorted=False)
        _, state = self.encoder(packed)
        hidden = state[0] if self.kind == "lstm" else state
        return self.classifier(self.dropout(hidden[-1])).squeeze(-1)


def load_checkpoint(path, device="cpu"):
    """Load a trusted local experiment checkpoint and return (model, metadata)."""
    checkpoint = torch.load(Path(path), map_location=device, weights_only=False)
    model = SentimentRNN(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint
