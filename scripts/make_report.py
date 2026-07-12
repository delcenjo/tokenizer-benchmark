#!/usr/bin/env python3
"""Regenerate the results table in README.md from results/results.json.

Usage: python scripts/make_report.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tokbench.report import main  # noqa: E402

if __name__ == "__main__":
    main()
