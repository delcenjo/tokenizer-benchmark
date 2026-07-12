"""Command-line entry point: python -m tokbench <command>.

Commands:
  fetch      download pinned corpora/tokenizer files, build the 3 eval corpora
  train-own  retrain the repo owner's BPE to an 8k vocab on tiny-shakespeare
  run        benchmark every tokenizer against every corpus, write results.json
  report     regenerate the results table in README.md from results.json
  run-all    fetch -> train-own -> run -> report, in order
"""

from __future__ import annotations

import argparse
import json

from tokbench import corpora, report
from tokbench.adapters import build_all_adapters
from tokbench.metrics import evaluate
from tokbench.train_own import train_own_bpe

RESULTS_PATH = corpora.ROOT / "results" / "results.json"


def cmd_fetch(args: argparse.Namespace) -> None:
    print("fetching pinned assets (books + tokenizer files)...")
    for name, path in corpora.fetch_all_assets(force=args.force).items():
        print(f"  ok  {name} -> {path}")
    print("building evaluation corpora (en / es / code)...")
    for name, path in corpora.build_all_corpora(force=args.force).items():
        print(f"  ok  {name}: {path} ({path.stat().st_size:,} bytes)")


def cmd_train_own(args: argparse.Namespace) -> None:
    metadata = train_own_bpe(vocab_size=args.vocab_size)
    print(json.dumps(metadata, indent=2))


def cmd_run(args: argparse.Namespace) -> None:
    adapters = build_all_adapters()
    results = []
    for corpus_name in ("en", "es", "code"):
        text = corpora.load_corpus(corpus_name)
        for adapter_name, adapter in adapters.items():
            print(f"benchmarking {adapter_name} on {corpus_name}...")
            row = evaluate(adapter, text, speed_runs=args.speed_runs)
            row["corpus"] = corpus_name
            results.append(row)

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(results)} rows -> {RESULTS_PATH}")


def cmd_report(_args: argparse.Namespace) -> None:
    report.main()


def cmd_run_all(args: argparse.Namespace) -> None:
    cmd_fetch(args)
    cmd_train_own(args)
    cmd_run(args)
    cmd_report(args)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m tokbench", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_fetch = sub.add_parser("fetch", help="download corpora and tokenizer files")
    p_fetch.add_argument("--force", action="store_true")
    p_fetch.set_defaults(func=cmd_fetch)

    p_train = sub.add_parser("train-own", help="retrain the own BPE tokenizer")
    p_train.add_argument("--vocab-size", type=int, default=8000)
    p_train.set_defaults(func=cmd_train_own)

    p_run = sub.add_parser("run", help="run the benchmark, write results.json")
    p_run.add_argument("--speed-runs", type=int, default=5)
    p_run.set_defaults(func=cmd_run)

    p_report = sub.add_parser("report", help="regenerate the README results table")
    p_report.set_defaults(func=cmd_report)

    p_all = sub.add_parser("run-all", help="fetch, train-own, run, report")
    p_all.add_argument("--force", action="store_true")
    p_all.add_argument("--vocab-size", type=int, default=8000)
    p_all.add_argument("--speed-runs", type=int, default=5)
    p_all.set_defaults(func=cmd_run_all)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
