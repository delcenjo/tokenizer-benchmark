from __future__ import annotations

from dataclasses import dataclass

from tokbench.metrics import (
    bytes_per_token,
    evaluate,
    fertility,
    measure_speed,
    unk_rate_pct,
    word_count,
)


def test_word_count_whitespace_split():
    assert word_count("the cat sat") == 3
    assert word_count("  extra   spaces  ") == 2
    assert word_count("") == 0


def test_fertility_tokens_per_word():
    assert fertility(6, "the cat sat") == 2.0


def test_fertility_empty_text_is_nan():
    import math

    assert math.isnan(fertility(0, ""))


def test_bytes_per_token_ascii():
    # "hola" is 4 ascii bytes; 2 tokens -> 2.0 bytes/token
    assert bytes_per_token(2, "hola") == 2.0


def test_bytes_per_token_multibyte():
    # each of the 4 "n"i" chars is a 2-byte UTF-8 sequence when accented
    text = "ñññ"
    assert bytes_per_token(3, text) == 2.0


def test_unk_rate_none_when_no_unk_concept():
    assert unk_rate_pct(None, 10) is None


def test_unk_rate_percentage():
    assert unk_rate_pct(1, 4) == 25.0


def test_unk_rate_zero_unks():
    assert unk_rate_pct(0, 4) == 0.0


@dataclass
class _FakeResult:
    token_count: int
    unk_count: int | None = None


class _FakeAdapter:
    """A tiny stand-in tokenizer: one token per whitespace-split word."""

    name = "fake"
    vocab_size = 42

    def encode(self, text: str):
        return _FakeResult(token_count=len(text.split()))


def test_measure_speed_returns_median_of_runs():
    adapter = _FakeAdapter()
    result = measure_speed(adapter, "the cat sat on the mat", runs=5)
    assert len(result.runs_mb_s) == 5
    assert result.median_mb_s > 0


def test_evaluate_end_to_end_with_fake_adapter():
    adapter = _FakeAdapter()
    text = "the cat sat on the mat"
    row = evaluate(adapter, text, speed_runs=2)
    assert row["tokenizer"] == "fake"
    assert row["vocab_size"] == 42
    assert row["tokens"] == 6
    assert row["words"] == 6
    assert row["fertility_tokens_per_word"] == 1.0
    assert row["unk_rate_pct"] is None
    assert row["speed_mb_s_median"] > 0
    assert len(row["speed_mb_s_runs"]) == 2


class _FakeUnkAdapter:
    name = "fake-unk"
    vocab_size = 10

    def encode(self, text: str):
        words = text.split()
        # pretend every word starting with "z" is unknown
        unk = sum(1 for w in words if w.startswith("z"))
        return _FakeResult(token_count=len(words), unk_count=unk)


def test_evaluate_reports_unk_rate_when_present():
    adapter = _FakeUnkAdapter()
    row = evaluate(adapter, "zebra cat zoo dog", speed_runs=1)
    assert row["unk_rate_pct"] == 50.0
