"""Render results/results.json as a markdown table and splice it into README.md."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS_PATH = ROOT / "results" / "results.json"
README_PATH = ROOT / "README.md"

START_MARKER = "<!-- RESULTS:START -->"
END_MARKER = "<!-- RESULTS:END -->"

CORPUS_LABELS = {
    "en": "English (Pride and Prejudice)",
    "es": "Spanish (Don Quijote)",
    "code": "Code (stdlib)",
}


def _fmt(value) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def render_table(results: list[dict]) -> str:
    header = (
        "| Corpus | Tokenizer | Vocab size | Tokens | Fertility (tok/word) "
        "| Bytes/token | Unk rate % | Speed (MB/s, median of 5) |\n"
        "|---|---|---:|---:|---:|---:|---:|---:|\n"
    )
    rows = []
    for row in results:
        rows.append(
            "| {corpus} | {tok} | {vocab} | {tokens} | {fert} | {bpt} | {unk} | {speed} |".format(
                corpus=CORPUS_LABELS.get(row["corpus"], row["corpus"]),
                tok=row["tokenizer"],
                vocab=f"{row['vocab_size']:,}",
                tokens=f"{row['tokens']:,}",
                fert=_fmt(row["fertility_tokens_per_word"]),
                bpt=_fmt(row["bytes_per_token"]),
                unk=_fmt(row["unk_rate_pct"]),
                speed=_fmt(row["speed_mb_s_median"]),
            )
        )
    return header + "\n".join(rows) + "\n"


def update_readme(results: list[dict]) -> None:
    table = render_table(results)
    readme = README_PATH.read_text(encoding="utf-8")
    if START_MARKER not in readme or END_MARKER not in readme:
        raise ValueError(f"README.md is missing {START_MARKER}/{END_MARKER} markers")
    before, rest = readme.split(START_MARKER, 1)
    _, after = rest.split(END_MARKER, 1)
    new_readme = f"{before}{START_MARKER}\n\n{table}\n{END_MARKER}{after}"
    README_PATH.write_text(new_readme, encoding="utf-8")


def main() -> None:
    results = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    update_readme(results)
    print(f"README.md updated from {RESULTS_PATH} ({len(results)} rows)")


if __name__ == "__main__":
    main()
