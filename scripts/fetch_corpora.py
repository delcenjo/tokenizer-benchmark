#!/usr/bin/env python3
"""Download the pinned corpora/tokenizer files and build the evaluation corpora.

Downloads (all checked against a sha256 pinned in ``tokbench.corpora``):

- Pride and Prejudice, Project Gutenberg #1342 (English)
- Don Quijote, Project Gutenberg #2000 (Spanish)
- tiny-shakespeare (training corpus for the 8k-vocab retrain of the own BPE)
- gpt2 tokenizer.json and bert-base-multilingual-cased tokenizer.json from
  huggingface.co (no auth required, both are public repos)

Then strips Gutenberg boilerplate, trims every text corpus to the same byte
budget, and assembles a fixed, deterministic code corpus from the local
Python standard library. See ``tokbench.corpora`` for the exact logic.

Usage: python scripts/fetch_corpora.py [--force]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tokbench import corpora  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--force", action="store_true", help="re-download even if a valid cached copy exists"
    )
    args = parser.parse_args()

    print("fetching pinned assets (books + tokenizer files)...")
    assets = corpora.fetch_all_assets(force=args.force)
    for name, path in assets.items():
        print(f"  ok  {name} -> {path}")

    print("building evaluation corpora (en / es / code)...")
    built = corpora.build_all_corpora(force=args.force)
    for name, path in built.items():
        size = path.stat().st_size
        print(f"  ok  {name}: {path} ({size:,} bytes)")

    print(f"manifest -> {corpora.CORPORA_DIR / 'manifest.txt'}")


if __name__ == "__main__":
    main()
