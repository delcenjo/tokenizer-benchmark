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
| `tiktoken-cl100k_base` | 100,277 | byte-level BPE | OpenAI, multilingual (GPT-3.5/GPT-4) |
| `tiktoken-o200k_base` | 200,019 | byte-level BPE | OpenAI, multilingual (GPT-4o) |
| `hf-gpt2` | 50,257 | byte-level BPE | WebText, English-heavy |
| `hf-bert-base-multilingual-cased` | 119,547 | WordPiece | Wikipedia, 104 languages |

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

Three ~650-700KB corpora, each trimmed to a fixed, documented byte budget so
metrics are comparable across languages instead of being an artifact of text
length (the cap is set by the shortest source, Pride and Prejudice):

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
- **speed (MB/s)** — median of 5 timed encodes of the whole corpus, after one
  discarded warmup encode.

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

_run `python -m tokbench run-all` to populate this table_

<!-- RESULTS:END -->

## What I learned

_(filled in after running the benchmark for real — see below)_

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
