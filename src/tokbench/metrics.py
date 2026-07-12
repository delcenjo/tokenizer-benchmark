"""The four metrics computed for every (tokenizer, corpus) pair.

fertility        tokens / words, using whitespace-split word counts. This is
                  the standard proxy used in tokenizer papers (e.g. Rust et
                  al. 2021): it is a rough word boundary for languages that
                  don't use whitespace, and for code it undercounts "words"
                  since operators glue to identifiers, but it is cheap,
                  language-agnostic and consistent across every contender.
bytes_per_token   UTF-8 bytes / tokens. Higher is more compact.
unk_rate_pct      % of tokens equal to the tokenizer's [UNK] id, or ``None``
                  for byte-level tokenizers that have no UNK concept (every
                  byte is representable, so this is 0 by construction rather
                  than a meaningful measurement).
speed_mb_s        input MB / wall-clock seconds to encode, median of several
                  timed runs after a discarded warmup run.

All four are computed over a fixed SAMPLE_BYTES prefix of each corpus, not
the full ~700KB file. Reason: own-bpe-8k's from-scratch encode() rescans the
whole token sequence on every merge pass, so its cost grows faster than
linearly with input length -- a single encode of a 150,000-byte slice of the
English corpus (its best matching language, so closest to a worst case)
measured at ~56s, and speed needs a warmup plus 5 timed passes on top of
that. Across 3 corpora that's the better part of an hour for one contender.
SAMPLE_BYTES keeps the whole benchmark practical while still using a sample
large enough (tens of thousands of words) for stable ratios, and --
crucially -- the same sample size is used for every tokenizer on a given
corpus, so the comparison stays apples-to-apples. Exact per-run timings are
in results/results.json.
"""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass
from typing import Protocol

from tokbench.corpora import trim_to_bytes

# ~33s for a single own-bpe-8k encode of the English corpus at this size
# (measured, its slowest case); large enough for stable fertility/bytes-per-
# token/speed readings, small enough that the full benchmark finishes in
# minutes rather than the better part of an hour.
SAMPLE_BYTES = 100_000


class _Encodable(Protocol):
    name: str
    vocab_size: int

    def encode(self, text: str): ...


def word_count(text: str) -> int:
    """Whitespace-based word count, used as the denominator for fertility."""
    return len(text.split())


def fertility(token_count: int, text: str) -> float:
    words = word_count(text)
    if words == 0:
        return float("nan")
    return token_count / words


def bytes_per_token(token_count: int, text: str) -> float:
    if token_count == 0:
        return float("nan")
    return len(text.encode("utf-8")) / token_count


def unk_rate_pct(unk_count: int | None, token_count: int) -> float | None:
    if unk_count is None:
        return None
    if token_count == 0:
        return float("nan")
    return (unk_count / token_count) * 100


@dataclass(frozen=True)
class SpeedResult:
    median_mb_s: float
    runs_mb_s: list[float]


def measure_speed(adapter: _Encodable, text: str, *, runs: int = 5) -> SpeedResult:
    """Median MB/s over ``runs`` timed encodes, after one untimed warmup encode."""
    size_mb = len(text.encode("utf-8")) / 1_000_000
    adapter.encode(text)  # warmup: pays for lazy imports / caches, not timed
    throughputs = []
    for _ in range(runs):
        start = time.perf_counter()
        adapter.encode(text)
        elapsed = time.perf_counter() - start
        throughputs.append(size_mb / elapsed if elapsed > 0 else float("inf"))
    return SpeedResult(median_mb_s=statistics.median(throughputs), runs_mb_s=throughputs)


def evaluate(
    adapter: _Encodable,
    text: str,
    *,
    speed_runs: int = 5,
    sample_bytes: int = SAMPLE_BYTES,
) -> dict:
    """Run one tokenizer over a fixed-size sample of one corpus, return every metric."""
    sample = trim_to_bytes(text, sample_bytes)
    result = adapter.encode(sample)
    speed = measure_speed(adapter, sample, runs=speed_runs)
    unk = unk_rate_pct(result.unk_count, result.token_count)
    return {
        "tokenizer": adapter.name,
        "vocab_size": adapter.vocab_size,
        "tokens": result.token_count,
        "words": word_count(sample),
        "bytes": len(sample.encode("utf-8")),
        "fertility_tokens_per_word": round(fertility(result.token_count, sample), 4),
        "bytes_per_token": round(bytes_per_token(result.token_count, sample), 4),
        "unk_rate_pct": round(unk, 4) if unk is not None else None,
        "speed_mb_s_median": round(speed.median_mb_s, 3),
        "speed_mb_s_runs": [round(x, 3) for x in speed.runs_mb_s],
    }
