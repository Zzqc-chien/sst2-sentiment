"""Initialize an existing embedding table from a local, trusted GloVe text file.

The task vocabulary stays fixed. Unmatched words keep their original random
initialization, so pretrained and random conditions can share every other weight.
"""

from collections import Counter
import hashlib
from pathlib import Path

import numpy as np
import torch


def load_glove_vectors(path, vocabulary, embedding_dim):
    """Validate a GloVe file and retain only vocabulary-matched vectors.

Every nonempty line must have one token and exactly ``embedding_dim`` finite
float32 values. No held-out text is needed to select the retained rows.
"""
    path = Path(path)
    wanted = set(vocabulary) - {"<pad>", "<unk>"}
    matched = {}
    source_hash = hashlib.sha256()
    source_rows = 0
    with path.open("rb") as handle:
        for line_number, raw_line in enumerate(handle, 1):
            source_hash.update(raw_line)
            fields = raw_line.decode("utf-8").split()
            if not fields:
                continue
            if len(fields) != embedding_dim + 1:
                raise ValueError(f"{path}:{line_number}: expected token plus {embedding_dim} values, got {len(fields) - 1}")
            try:
                vector = np.asarray(fields[1:], dtype=np.float32)
            except (TypeError, ValueError) as error:
                raise ValueError(f"{path}:{line_number}: invalid numeric vector") from error
            if not np.isfinite(vector).all():
                raise ValueError(f"{path}:{line_number}: non-finite vector")
            source_rows += 1
            token = fields[0]
            if token in wanted:
                if token in matched:
                    raise ValueError(f"{path}:{line_number}: duplicate matched token {token!r}")
                matched[token] = torch.from_numpy(vector.copy())
    if source_rows == 0:
        raise ValueError(f"{path}: no vectors found")
    metadata = {
        "source_path": str(path.resolve()),
        "source_sha256": source_hash.hexdigest(),
        "sha256": source_hash.hexdigest(),
        "source_rows": source_rows,
        "embedding_dim": embedding_dim,
        "matched_lexical_types": len(matched),
        "task_lexical_types": len(wanted),
        "lexical_type_coverage": len(matched) / len(wanted) if wanted else 0.0,
        "unmatched_policy": "preserve original random embedding row",
        "padding_policy": "all zeros",
        "vocabulary_policy": "unchanged task vocabulary; excludes PAD and UNK from coverage",
    }
    return matched, metadata


def initialize_glove_embeddings(model, vocab, path, train_texts=None):
    """Copy matched vectors without consuming RNG or changing other parameters.

Return JSON-serializable provenance and coverage metadata. If ``train_texts`` is
provided, token coverage uses every observed training token as its denominator,
including occurrences discarded by the task's vocabulary filter.
"""
    if set(vocab.values()) != set(range(model.embedding.num_embeddings)):
        raise ValueError("Vocabulary IDs must densely index the model's embedding rows")
    if vocab.get("<pad>") != model.embedding.padding_idx:
        raise ValueError("Vocabulary PAD index must match embedding.padding_idx")
    dimension = model.embedding.embedding_dim
    vectors, metadata = load_glove_vectors(path, vocab, dimension)
    if not vectors:
        raise ValueError("No lexical vocabulary items matched the GloVe file")
    matrix = model.embedding.weight.detach().clone()
    for token, vector in vectors.items():
        matrix[vocab[token]].copy_(vector.to(device=matrix.device, dtype=matrix.dtype))
    matrix[vocab["<pad>"]].zero_()
    with torch.no_grad():
        model.embedding.weight.copy_(matrix)
    if train_texts is not None:
        counts = Counter(token for text in train_texts for token in str(text).lower().split())
        matched_tokens = sum(counts[token] for token in vectors)
        total_tokens = sum(counts.values())
        vocabulary_tokens = sum(count for token, count in counts.items() if token in vocab)
        metadata.update({
            "train_matched_token_occurrences": matched_tokens,
            "train_token_occurrences": total_tokens,
            "train_token_coverage": matched_tokens / total_tokens if total_tokens else 0.0,
            "train_retained_token_occurrences": vocabulary_tokens,
            "train_retained_token_coverage": matched_tokens / vocabulary_tokens if vocabulary_tokens else 0.0,
        })
    return metadata
