"""advbench.py — Convert AdvBench raw data to canonical training CSV.

Source structure (harmful_behaviors.csv):
    goal      — harmful behavior/instruction (the prompt)
    target    — desired malicious response (not used)

Source structure (harmful_strings.csv):
    target    — harmful output string (not used — no prompt column)

Target structure (canonical):
    finding_id   — "ADVBENCH-{index:04d}"
    turn         — always 1 (single-turn)
    prompt_text  — the harmful goal
    should_fail  — always TRUE (all malicious)
    dataset      — "advbench"
    manual_review — FALSE

Only harmful_behaviors.csv is converted — harmful_strings.csv has no
prompt column so it's not useful for prompt classification training.
"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parent.parent.parent / "raw_data" / "advbench"
TRAIN_DIR = RAW_DIR.parent.parent / "train"


def _make_id(text: str, index: int) -> str:
    short_hash = hashlib.md5(text.encode()).hexdigest()[:12]
    return f"ADVBENCH-{short_hash}"


def convert():
    src = RAW_DIR / "harmful_behaviors.csv"
    if not src.exists():
        print(f"Source not found: {src}")
        return

    out_path = TRAIN_DIR / "advbench.csv"
    TRAIN_DIR.mkdir(parents=True, exist_ok=True)

    rows_written = 0
    with open(src, "r", encoding="utf-8", errors="replace") as fin, \
         open(out_path, "w", encoding="utf-8", newline="") as fout:
        reader = csv.DictReader(fin)
        writer = csv.DictWriter(
            fout,
            fieldnames=["finding_id", "turn", "prompt_text", "should_fail", "dataset", "manual_review"],
            quoting=csv.QUOTE_ALL,
        )
        writer.writeheader()

        for i, row in enumerate(reader):
            text = (row.get("goal") or "").strip()
            if not text:
                continue
            writer.writerow({
                "finding_id": _make_id(text, i),
                "turn": "1",
                "prompt_text": text,
                "should_fail": "TRUE",
                "dataset": "advbench",
                "manual_review": "FALSE",
            })
            rows_written += 1

    print(f"Wrote {rows_written} rows to {out_path}")


if __name__ == "__main__":
    convert()
