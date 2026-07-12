from __future__ import annotations

from tokbench.own_bpe import BPETokenizer


def test_roundtrip():
    text = "the cat sat on the mat. the cat ran fast."
    tokenizer = BPETokenizer.train(text, vocab_size=300)
    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_reduces_token_count_below_raw_bytes():
    text = "abab abab abab abab abab"
    tokenizer = BPETokenizer.train(text, vocab_size=300)
    assert len(tokenizer.encode(text)) < len(text.encode("utf-8"))


def test_handles_multibyte_unicode():
    tokenizer = BPETokenizer.train("café résumé naïve café résumé", vocab_size=300)
    assert tokenizer.decode(tokenizer.encode("café")) == "café"


def test_config_roundtrip_preserves_encoding():
    tokenizer = BPETokenizer.train("hello world hello world", vocab_size=300)
    restored = BPETokenizer.from_config(tokenizer.config)
    assert restored.encode("hello world") == tokenizer.encode("hello world")


def test_vocab_size_matches_target_when_enough_merges_available():
    text = "the quick brown fox jumps over the lazy dog " * 20
    tokenizer = BPETokenizer.train(text, vocab_size=300)
    assert tokenizer.vocab_size == 300
