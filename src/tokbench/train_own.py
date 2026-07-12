"""Retrain the repo owner's own BPE tokenizer to a size comparable with modern vocabs.

The char-transformer checkpoint (checkpoints/bpe.pt in
delcenjo/transformer-from-scratch) trained this same algorithm to a 512-token
vocabulary, because that repo is about a tiny language model, not a
tokenizer. A 512-token vocab is too small to compare meaningfully against
tokenizers with 50k-200k tokens: nearly every difference would just be "512
is a lot smaller than 100k", which is true but uninteresting.

So this benchmark retrains the exact same, unmodified algorithm (vendored in
tokbench.own_bpe, see that file's docstring) on the same training corpus
(tiny-shakespeare, English only) up to an 8,000-token vocabulary -- still an
order of magnitude smaller than cl100k_base, but big enough that the
comparison is mostly about *what the tokenizer was trained on* (English
prose) rather than *how many tokens it has*.
"""

from __future__ import annotations

import json
import time

from tokbench import corpora
from tokbench.own_bpe import BPETokenizer

OUT_DIR = corpora.ROOT / "data" / "own_bpe"
VOCAB_PATH = OUT_DIR / "vocab.json"
METADATA_PATH = OUT_DIR / "train_metadata.json"

DEFAULT_VOCAB_SIZE = 8000


def train_own_bpe(vocab_size: int = DEFAULT_VOCAB_SIZE) -> dict:
    corpora.download(corpora.TINY_SHAKESPEARE)
    text = (corpora.RAW_DIR / corpora.TINY_SHAKESPEARE.filename).read_text(encoding="utf-8")

    start = time.perf_counter()
    tokenizer = BPETokenizer.train(text, vocab_size=vocab_size)
    elapsed = time.perf_counter() - start

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    VOCAB_PATH.write_text(json.dumps(tokenizer.config), encoding="utf-8")

    metadata = {
        "algorithm": "tokbench.own_bpe.BPETokenizer (vendored, unchanged, from "
        "delcenjo/transformer-from-scratch src/chartransformer/tokenizer.py)",
        "training_corpus": "tiny-shakespeare (English only)",
        "training_corpus_bytes": len(text.encode("utf-8")),
        "target_vocab_size": vocab_size,
        "actual_vocab_size": tokenizer.vocab_size,
        "merges_learned": tokenizer.vocab_size - 256,
        "train_seconds": round(elapsed, 2),
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


if __name__ == "__main__":
    result = train_own_bpe()
    print(json.dumps(result, indent=2))
