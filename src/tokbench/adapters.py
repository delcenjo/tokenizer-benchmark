"""Adapters giving every contender tokenizer the same encode() interface.

Five contenders, three families:

- own-bpe-8k: this repo owner's from-scratch byte-level BPE (vendored in
  ``tokbench.own_bpe``), retrained to an 8,000 vocab on tiny-shakespeare.
  See scripts/train_own_bpe.py for why it is retrained rather than loaded
  straight from the char-transformer checkpoint.
- tiktoken cl100k_base / o200k_base: OpenAI's production byte-level BPEs.
- Hugging Face `tokenizers`: gpt2 (byte-level BPE) and
  bert-base-multilingual-cased (WordPiece, the only contender with a real
  [UNK] token).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from tokbench import corpora
from tokbench.own_bpe import BPETokenizer

OWN_BPE_VOCAB_PATH = corpora.ROOT / "data" / "own_bpe" / "vocab.json"


@dataclass(frozen=True)
class EncodeResult:
    token_count: int
    unk_count: int | None  # None means "this tokenizer has no UNK concept"


class TokenizerAdapter(Protocol):
    name: str
    vocab_size: int

    def encode(self, text: str) -> EncodeResult: ...


class OwnBPEAdapter:
    """The repo owner's from-scratch byte-level BPE, loaded from a trained vocab."""

    name = "own-bpe-8k"

    def __init__(self, vocab_path: Path = OWN_BPE_VOCAB_PATH):
        if not vocab_path.exists():
            raise FileNotFoundError(
                f"{vocab_path} not found -- run scripts/train_own_bpe.py first"
            )
        config = json.loads(vocab_path.read_text(encoding="utf-8"))
        self._tokenizer = BPETokenizer.from_config(config)
        self.vocab_size = self._tokenizer.vocab_size

    def encode(self, text: str) -> EncodeResult:
        ids = self._tokenizer.encode(text)
        return EncodeResult(token_count=len(ids), unk_count=None)


class TiktokenAdapter:
    """OpenAI's byte-level BPEs via the tiktoken library."""

    def __init__(self, encoding_name: str):
        import tiktoken

        self.name = encoding_name
        self._encoding = tiktoken.get_encoding(encoding_name)
        self.vocab_size = self._encoding.n_vocab

    def encode(self, text: str) -> EncodeResult:
        # disallowed_special=() so incidental substrings like "<|endoftext|>"
        # appearing in a corpus don't raise -- they're just ordinary text here.
        ids = self._encoding.encode(text, disallowed_special=())
        return EncodeResult(token_count=len(ids), unk_count=None)


class HFTokenizerAdapter:
    """A tokenizer loaded from a Hugging Face ``tokenizer.json`` via the `tokenizers` lib."""

    def __init__(self, tokenizer_json_path: Path, name: str, unk_token: str | None = None):
        from tokenizers import Tokenizer

        self.name = name
        self._tokenizer = Tokenizer.from_file(str(tokenizer_json_path))
        self.vocab_size = self._tokenizer.get_vocab_size()
        self._unk_id = self._tokenizer.token_to_id(unk_token) if unk_token else None

    def encode(self, text: str) -> EncodeResult:
        ids = self._tokenizer.encode(text).ids
        unk_count = None
        if self._unk_id is not None:
            unk_count = sum(1 for i in ids if i == self._unk_id)
        return EncodeResult(token_count=len(ids), unk_count=unk_count)


def build_all_adapters() -> dict[str, TokenizerAdapter]:
    """Instantiate every contender. Downloads HF tokenizer files if not cached."""
    gpt2_path = corpora.download(corpora.GPT2_TOKENIZER_JSON)
    bert_path = corpora.download(corpora.BERT_MULTILINGUAL_TOKENIZER_JSON)

    adapters: dict[str, TokenizerAdapter] = {
        "own-bpe-8k": OwnBPEAdapter(),
        "tiktoken-cl100k_base": TiktokenAdapter("cl100k_base"),
        "tiktoken-o200k_base": TiktokenAdapter("o200k_base"),
        "hf-gpt2": HFTokenizerAdapter(gpt2_path, "hf-gpt2"),
        "hf-bert-base-multilingual-cased": HFTokenizerAdapter(
            bert_path, "hf-bert-base-multilingual-cased", unk_token="[UNK]"
        ),
    }
    return adapters
