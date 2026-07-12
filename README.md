# tokenizer-benchmark

![CI](https://github.com/delcenjo/tokenizer-benchmark/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

A reproducible benchmark that measures what actually changes between
tokenizers: fertility, bytes per token, unknown-token rate and encoding
speed, across English, Spanish and Python source code.

It compares my own from-scratch byte-pair encoder (from
[transformer-from-scratch](https://github.com/delcenjo/transformer-from-scratch),
retrained here to a larger vocabulary, see below) against four tokenizers
used in production systems: OpenAI's `cl100k_base` and `o200k_base` via
[tiktoken](https://github.com/openai/tiktoken), and GPT-2 and
`bert-base-multilingual-cased` via Hugging Face's
[tokenizers](https://github.com/huggingface/tokenizers).

## Why

Vocab size and training data are usually discussed in the abstract ("GPT-4's
tokenizer is more efficient in non-English languages"). This repo runs the
numbers on real text instead of repeating that claim: same corpora, same
metrics, every tokenizer under identical conditions, so the differences are
measured rather than assumed.

## Contenders

| name | vocab size | family | training data |
|---|---:|---|---|
| `own-bpe-8k` | 8,000 | byte-level BPE | tiny-shakespeare (English only) |
| `cl100k_base` | 100,277 | byte-level BPE (tiktoken) | OpenAI, multilingual (GPT-3.5/GPT-4) |
| `o200k_base` | 200,019 | byte-level BPE (tiktoken) | OpenAI, multilingual (GPT-4o) |
| `hf-gpt2` | 50,257 | byte-level BPE (HF tokenizers) | WebText, English-heavy |
| `hf-bert-base-multilingual-cased` | 119,547 | WordPiece (HF tokenizers) | Wikipedia, 104 languages |

`own-bpe-8k` is the algorithm in
`src/chartransformer/tokenizer.py` of `transformer-from-scratch`, vendored
unchanged into `src/tokbench/own_bpe.py` (see that file's docstring). The
checkpoint shipped in that repo (`checkpoints/bpe.pt`) trained it to a
512-token vocabulary, because that project is about a small language model,
not a tokenizer — comparing a 512-token vocab against 100k+ token vocabs
would mostly measure "512 is a lot smaller than 100k", which isn't
interesting. `scripts/train_own_bpe.py` retrains the same unmodified
algorithm on the same corpus (tiny-shakespeare) up to an 8,000-token
vocabulary, still an order of magnitude smaller than the others but large
enough that the comparison is dominated by *what it was trained on* rather
than *how many tokens it has*. Exact merge count and training time are
recorded in `data/own_bpe/train_metadata.json` after training.

## Corpora

Three ~700KB corpora (699,950 / 699,963 / 699,865 bytes for en/es/code —
see `data/corpora/manifest.txt` after fetching), each trimmed to a fixed,
documented byte budget so corpus size isn't a confound (the cap is set by
the shortest source, Pride and Prejudice):

| corpus | source | notes |
|---|---|---|
| `en` | Project Gutenberg #1342, *Pride and Prejudice* | Gutenberg license header/footer stripped |
| `es` | Project Gutenberg #2000, *Don Quijote* | same |
| `code` | local Python standard library | sorted top-level `.py` modules, concatenated in order up to the byte budget; no file split mid-way |

All downloads are pinned to a sha256 checksum in `src/tokbench/corpora.py`
and verified on fetch. No dataset requires authentication.

## Metrics

- **fertility** — tokens / words (whitespace word count). Standard proxy from
  tokenizer literature; imperfect for code, consistent across contenders.
- **bytes/token** — UTF-8 bytes / tokens. Higher means more compact.
- **unk rate %** — tokens equal to `[UNK]`. `None` for byte-level tokenizers,
  which have no UNK concept (every byte is representable by construction).
- **speed (MB/s)** — median of 5 timed encodes, after one discarded warmup
  encode.

All four metrics are computed on a fixed 100,000-byte prefix of each
~700,000-byte corpus, not the full file — the same prefix, for every
tokenizer, on a given corpus. This wasn't the original plan; it's a
consequence of actually running `own-bpe-8k`. Its `encode()` is the
unmodified from-scratch algorithm from `transformer-from-scratch`: every
merge pass rescans the whole token sequence, so cost grows faster than
linearly with input length. Measured directly: encoding a 150,000-byte slice
of the English corpus (its best-matching language, i.e. closest to a worst
case) took 56 seconds for a *single* pass; encoding 60,000 bytes took 20.7s;
5,000 bytes took 0.44s. Encoding the full corpus six times over (one warmup +
five timed runs, per the speed methodology) would have taken on the order of
an hour for `own-bpe-8k` on the English corpus alone, and the run would have
needed to repeat that for Spanish and code. 100,000 bytes keeps the whole
benchmark (5 tokenizers x 3 corpora) under 10 minutes while still being tens
of thousands of words per corpus, comfortably enough for stable ratios. This
is a compute-budget decision, not a hidden one — call it out because a
different sample size would move the absolute numbers slightly (though not
the ordering or the size of the gaps, which is what this benchmark is
about).

## Reproduce

```
uv sync --extra dev
python -m tokbench run-all
```

This downloads the corpora, retrains `own-bpe-8k`, runs the benchmark, and
regenerates the results table below. Steps can also be run individually:

```
python -m tokbench fetch            # download + build the 3 corpora
python -m tokbench train-own        # retrain own-bpe-8k
python -m tokbench run              # write results/results.json
python -m tokbench report           # update this README from results.json
```

`scripts/fetch_corpora.py` and `scripts/make_report.py` are standalone
equivalents of `fetch` and `report` for anyone who wants to read the
pinned URLs/checksums or the table generator without going through the CLI.

## Results

<!-- RESULTS:START -->

| Corpus | Tokenizer | Vocab size | Tokens | Fertility (tok/word) | Bytes/token | Unk rate % | Speed (MB/s, median of 5) |
|---|---|---:|---:|---:|---:|---:|---:|
| English (Pride and Prejudice) | own-bpe-8k | 8,000 | 34,643 | 2.120 | 2.886 | n/a | 0.003 |
| English (Pride and Prejudice) | cl100k_base | 100,277 | 22,864 | 1.399 | 4.372 | n/a | 15.775 |
| English (Pride and Prejudice) | o200k_base | 200,019 | 22,633 | 1.385 | 4.417 | n/a | 22.659 |
| English (Pride and Prejudice) | hf-gpt2 | 50,257 | 30,237 | 1.850 | 3.306 | n/a | 2.849 |
| English (Pride and Prejudice) | hf-bert-base-multilingual-cased | 119,547 | 23,487 | 1.437 | 4.256 | 3.585 | 2.875 |
| Spanish (Don Quijote) | own-bpe-8k | 8,000 | 50,155 | 2.832 | 1.993 | n/a | 0.008 |
| Spanish (Don Quijote) | cl100k_base | 100,277 | 30,628 | 1.729 | 3.264 | n/a | 12.969 |
| Spanish (Don Quijote) | o200k_base | 200,019 | 27,337 | 1.543 | 3.657 | n/a | 18.505 |
| Spanish (Don Quijote) | hf-gpt2 | 50,257 | 37,595 | 2.123 | 2.659 | n/a | 2.366 |
| Spanish (Don Quijote) | hf-bert-base-multilingual-cased | 119,547 | 27,217 | 1.537 | 3.673 | 0.456 | 2.404 |
| Code (stdlib) | own-bpe-8k | 8,000 | 57,337 | 5.966 | 1.744 | n/a | 0.006 |
| Code (stdlib) | cl100k_base | 100,277 | 21,976 | 2.287 | 4.549 | n/a | 13.036 |
| Code (stdlib) | o200k_base | 200,019 | 22,137 | 2.304 | 4.516 | n/a | 19.533 |
| Code (stdlib) | hf-gpt2 | 50,257 | 45,166 | 4.700 | 2.213 | n/a | 2.517 |
| Code (stdlib) | hf-bert-base-multilingual-cased | 119,547 | 27,416 | 2.853 | 3.647 | 0.015 | 2.572 |

<!-- RESULTS:END -->

## What I learned

**English-only training hurts, and it hurts most exactly where you'd expect.**
Fertility (tokens/word) for each tokenizer, relative to its own English
number:

| tokenizer | training data | ES vs EN | code vs EN |
|---|---|---:|---:|
| `own-bpe-8k` | English only | +33.6% | +181.4% |
| `hf-gpt2` | English-heavy (WebText) | +14.7% | +154.0% |
| `cl100k_base` | multilingual | +23.6% | +63.4% |
| `o200k_base` | multilingual | +11.4% | +66.3% |
| `hf-bert-base-multilingual-cased` | 104 languages, balanced | +6.9% | +98.5% |

`own-bpe-8k` needs 33.6% more tokens per word on Spanish than on English,
and 181% more on Python code — both the worst degradation of the five. That
part matched what I expected going in: it was trained on nothing but
Shakespeare, so its 7,744 merges are English bigrams and trigrams, and they
just don't fire on "que", "ción" or "def __init__". What I didn't expect
going in, and only found by running the numbers, is that vocab size alone
doesn't explain the gap: `hf-bert-base-multilingual-cased` has just under
60% of the vocabulary of `o200k_base` (119,547 vs 200,019) but the smaller
English-Spanish gap of the two (6.9% vs 11.4%) -- a smaller vocab
spent more evenly across languages beats a much larger one that still
leans English. What sets it apart isn't size, it's that Wikipedia in 104
languages actually contains a lot of Spanish, in roughly the proportion it
contains English. `cl100k_base` and `o200k_base` are explicitly multilingual
too, and it shows (11.4-23.6% vs `own-bpe-8k`'s 33.6%), but neither is as
balanced as a tokenizer trained specifically to spread its vocabulary evenly
across languages. Vocab size buys you more distinct tokens; training-data
balance is what decides which language they get spent on.

**Fertility and bytes/token disagree about code, and that disagreement is
informative.** By fertility, code is the worst case for every tokenizer here
-- unsurprising, since splitting on whitespace treats
`self.assertEqual(x, y)` as one "word" that then explodes into a dozen
tokens, which says more about the metric than the tokenizer (documented as a
known limitation in `src/tokbench/metrics.py`). But by bytes/token, a
different picture shows up: `cl100k_base` and `o200k_base` -- the two
tokenizers OpenAI trained with real code in the mix -- both compress the
Python corpus *more* tightly than English prose (4.549 vs 4.372 bytes/token
for `cl100k_base`; 4.516 vs 4.417 for `o200k_base`). Every other tokenizer
here compresses code *worse* than English (`own-bpe-8k`: 1.744 vs 2.886;
`hf-gpt2`: 2.213 vs 3.306; `hf-bert-base-multilingual-cased`: 3.647 vs
4.256). Indentation and repeated keywords should make code easy to compress
regardless of training data -- the fact that only the code-trained
tokenizers actually pull it off suggests fertility's "code is hard for
everyone" story is partly a metric artifact, and bytes/token is the more
trustworthy number for this particular corpus.

**The unk-rate numbers needed a second look before I believed them.**
`hf-bert-base-multilingual-cased` -- the one tokenizer here with a real
`[UNK]` token -- has a *higher* unk rate on English (3.585%) than on Spanish
(0.456%) or code (0.015%), which is backwards from what "English is its best
language" would predict. Pulling the actual unknown spans out explains it: all 842 unknowns on the
English corpus are curly quotes (`"` `"` `'` `'`), because the Gutenberg
edition of Pride and Prejudice uses typographic quote marks that never made
it into a 2018 WordPiece vocabulary. All 124 Spanish unknowns are em dashes
(`—`), which Don Quijote's edition uses for dialogue instead of quote marks.
This isn't a language-coverage
problem at all, it's a punctuation-set problem specific to how these two
Gutenberg editions were typeset -- and it would have been easy to report
"BERT struggles with English" without checking, which would have been wrong.

**`own-bpe-8k` is also 300-7,500x slower, and that's a separate finding
from all of the above.** Its median throughput is 0.003-0.008 MB/s across
the three corpora, against 2.4-22.7 MB/s for the other four -- the gap is
smallest against `hf-gpt2`/`hf-bert-base-multilingual-cased` (roughly
300-960x, corpus-dependent) and largest against `o200k_base` (up to
7,550x on the English corpus). That gap is
almost entirely an implementation-maturity gap, not an algorithm one: the
vendored `encode()` is a straight, unoptimized port of the merge-loop
described in BPE papers (rescan the whole sequence, find the earliest
learned merge, repeat), while tiktoken and Hugging Face `tokenizers` are
Rust with years of profiling behind them. It's real, and it's why this
benchmark measures speed and fertility on a 100,000-byte sample instead of
the full corpus (see Metrics above) -- but it says nothing about whether
byte-level BPE as an algorithm is fast or slow, only about this particular
from-scratch implementation of it.

## Tests

```
uv run pytest
uv run ruff check .
```

Tests cover the metric formulas (fertility, bytes/token, unk rate, speed
aggregation) and the corpus-trimming logic with small fixtures — they do not
need network access or the downloaded corpora.

## License

MIT, see `LICENSE`.
