"""Fetching and building the three evaluation corpora used by the benchmark.

Every corpus is public domain and reproducible from a URL pinned to a sha256
checksum, except the code corpus, which is assembled deterministically from the
Python standard library shipped with whatever interpreter runs the script (no
download needed, no copyright concerns).

All three corpora are trimmed to a fixed size so tokens/word, bytes/token and
MB/s are comparable across languages instead of being an artifact of corpus
length. The cap is set by the shortest source text (Pride and Prejudice), so
every corpus ends up close to 700,000 bytes -- see ``TARGET_BYTES``.
"""

from __future__ import annotations

import hashlib
import sys
import sysconfig
import urllib.request
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
CORPORA_DIR = ROOT / "data" / "corpora"

TARGET_BYTES = 700_000

# 30 top-level standard-library modules (sorted, underscore-prefixed files
# excluded) fit under TARGET_BYTES on CPython 3.12; see build_code_corpus().
CODE_TARGET_BYTES = TARGET_BYTES


@dataclass(frozen=True)
class RemoteAsset:
    """A file fetched over HTTP and checked against a pinned sha256 digest."""

    url: str
    sha256: str
    filename: str


# Project Gutenberg plain-text editions. Both mirror the canonical
# gutenberg.org cache path, which is the URL Gutenberg itself recommends for
# scripted downloads.
PRIDE_AND_PREJUDICE = RemoteAsset(
    url="https://www.gutenberg.org/cache/epub/1342/pg1342.txt",
    sha256="74f2665d6e6925fc2c17dec644bec9e87df478a0f1836822125e8acbb3777806",
    filename="pg1342_pride_and_prejudice.txt",
)

DON_QUIJOTE = RemoteAsset(
    url="https://www.gutenberg.org/cache/epub/2000/pg2000.txt",
    sha256="534f41d59f7142163fa0964076ac6351845c006ea6433778be637fac6d5b04d7",
    filename="pg2000_don_quijote.txt",
)

# The "tiny shakespeare" file used to train the char-transformer checkpoints,
# reused here as the training corpus for the 8k-vocab retrain of the
# repo owner's own BPE tokenizer. Same file as
# char-transformer/data/input.txt (verified by checksum), fetched instead of
# copied so this repo has no dependency on a sibling checkout.
TINY_SHAKESPEARE = RemoteAsset(
    url="https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
    sha256="86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed",
    filename="tinyshakespeare.txt",
)

GPT2_TOKENIZER_JSON = RemoteAsset(
    url="https://huggingface.co/gpt2/resolve/main/tokenizer.json",
    sha256="8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6",
    filename="gpt2_tokenizer.json",
)

BERT_MULTILINGUAL_TOKENIZER_JSON = RemoteAsset(
    url="https://huggingface.co/bert-base-multilingual-cased/resolve/main/tokenizer.json",
    sha256="f4a4d5bf7301717e261fafbe26e1eb967f6ba4cb3ae0ab7a29f4642ec229f386",
    filename="bert_base_multilingual_cased_tokenizer.json",
)

ALL_ASSETS = [
    PRIDE_AND_PREJUDICE,
    DON_QUIJOTE,
    TINY_SHAKESPEARE,
    GPT2_TOKENIZER_JSON,
    BERT_MULTILINGUAL_TOKENIZER_JSON,
]


def download(asset: RemoteAsset, *, force: bool = False) -> Path:
    """Download ``asset`` into data/raw/ and verify its sha256 digest."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    dest = RAW_DIR / asset.filename
    if dest.exists() and not force:
        digest = hashlib.sha256(dest.read_bytes()).hexdigest()
        if digest == asset.sha256:
            return dest
        # stale/corrupt local copy: re-download
    with urllib.request.urlopen(asset.url, timeout=60) as response:  # noqa: S310
        data = response.read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != asset.sha256:
        raise ValueError(
            f"checksum mismatch for {asset.url}: expected {asset.sha256}, got {digest}"
        )
    dest.write_bytes(data)
    return dest


def strip_gutenberg_boilerplate(raw_text: str, title_hint: str) -> str:
    """Drop the Project Gutenberg license header/footer, keep the book body.

    Gutenberg plain-text editions wrap the actual text between a
    "*** START OF THE PROJECT GUTENBERG EBOOK ... ***" marker and a matching
    "*** END ..." marker. ``title_hint`` is only used in the error message if
    the markers are not found, so a format change upstream fails loudly
    instead of silently shipping the license text as part of the corpus.
    """
    start_needle = "*** START OF THE PROJECT GUTENBERG EBOOK"
    end_needle = "*** END OF THE PROJECT GUTENBERG EBOOK"
    try:
        start = raw_text.index(start_needle)
        start = raw_text.index("\n", start) + 1
        end = raw_text.index(end_needle, start)
    except ValueError as exc:
        raise ValueError(f"could not find Gutenberg markers in {title_hint}") from exc
    return raw_text[start:end].strip("\n")


def trim_to_bytes(text: str, target_bytes: int) -> str:
    """Cut ``text`` down to at most ``target_bytes`` of UTF-8, on a line boundary."""
    encoded = text.encode("utf-8")
    if len(encoded) <= target_bytes:
        return text
    truncated = encoded[:target_bytes]
    while truncated:
        try:
            decoded = truncated.decode("utf-8")
            break
        except UnicodeDecodeError:
            truncated = truncated[:-1]
    else:
        return ""
    last_newline = decoded.rfind("\n")
    return decoded[:last_newline] if last_newline != -1 else decoded


def build_code_corpus(target_bytes: int = CODE_TARGET_BYTES) -> tuple[str, list[str]]:
    """Concatenate top-level stdlib modules, sorted by name, up to a byte budget.

    Walks the sorted file list once and greedily takes every file that still
    fits under ``target_bytes``, skipping (not stopping at) ones that don't --
    this packs the budget fuller than stopping at the first oversized file
    would, while staying fully deterministic for a given interpreter: same
    stdlib version always yields the same files in the same order. Files are
    never split, so the corpus stays valid Python; the manifest of files used
    is written out alongside the corpus so a run can be audited even if the
    interpreter's stdlib changes later.
    """
    stdlib_dir = Path(sysconfig.get_paths()["stdlib"])
    candidates = sorted(
        p for p in stdlib_dir.glob("*.py") if not p.name.startswith("_")
    )
    chosen: list[str] = []
    parts: list[str] = []
    total = 0
    for path in candidates:
        content = path.read_text(encoding="utf-8", errors="strict")
        size = len(content.encode("utf-8"))
        if total + size > target_bytes:
            continue
        parts.append(content)
        chosen.append(path.name)
        total += size
    return "\n\n".join(parts), chosen


def fetch_all_assets(*, force: bool = False) -> dict[str, Path]:
    """Download every pinned remote asset (books + HF tokenizer files) up front."""
    return {asset.filename: download(asset, force=force) for asset in ALL_ASSETS}


def build_all_corpora(*, target_bytes: int = TARGET_BYTES, force: bool = False) -> dict[str, Path]:
    """Download raw sources, derive the three trimmed corpora, write them to disk."""
    CORPORA_DIR.mkdir(parents=True, exist_ok=True)

    pp_raw = download(PRIDE_AND_PREJUDICE, force=force).read_text(encoding="utf-8")
    en_text = trim_to_bytes(
        strip_gutenberg_boilerplate(pp_raw, "Pride and Prejudice"), target_bytes
    )

    dq_raw = download(DON_QUIJOTE, force=force).read_text(encoding="utf-8")
    es_text = trim_to_bytes(strip_gutenberg_boilerplate(dq_raw, "Don Quijote"), target_bytes)

    code_text, code_files = build_code_corpus(target_bytes)

    paths = {}
    for name, text in (("en", en_text), ("es", es_text), ("code", code_text)):
        dest = CORPORA_DIR / f"{name}.txt"
        dest.write_text(text, encoding="utf-8")
        paths[name] = dest

    manifest = CORPORA_DIR / "manifest.txt"
    lines = [
        f"en: Pride and Prejudice (Project Gutenberg #1342), {len(en_text.encode('utf-8'))} bytes",
        f"es: Don Quijote (Project Gutenberg #2000), {len(es_text.encode('utf-8'))} bytes",
        f"code: {len(code_files)} stdlib modules "
        f"(python {sys.version.split()[0]}), {len(code_text.encode('utf-8'))} bytes",
        "code files: " + ", ".join(code_files),
    ]
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return paths


def load_corpus(name: str) -> str:
    """Read a previously built corpus ('en', 'es' or 'code') from disk."""
    path = CORPORA_DIR / f"{name}.txt"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found -- run `python -m tokbench.cli fetch` first"
        )
    return path.read_text(encoding="utf-8")
