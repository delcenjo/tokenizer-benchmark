#!/usr/bin/env python3
"""Retrain the repo owner's own BPE tokenizer to an 8k vocab on tiny-shakespeare.

See tokbench.train_own for why this retrains instead of loading the 512-vocab
char-transformer checkpoint directly.

Usage: python scripts/train_own_bpe.py [--vocab-size 8000]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tokbench.train_own import DEFAULT_VOCAB_SIZE, train_own_bpe  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vocab-size", type=int, default=DEFAULT_VOCAB_SIZE)
    args = parser.parse_args()

    print(f"training own-bpe on tiny-shakespeare, target vocab_size={args.vocab_size}...")
    metadata = train_own_bpe(vocab_size=args.vocab_size)
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
