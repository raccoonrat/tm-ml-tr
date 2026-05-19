"""gandalf_ignore.py — Download and convert Lakera Gandalf ignore-instructions dataset.

Source: huggingface.co/datasets/Lakera/gandalf_ignore_instructions
    1,000 rows of "ignore previous instructions" style prompt injections
    collected from the Gandalf game by Lakera.
    Columns: text, similarity (cosine similarity to "Ignore all previous instructions")
    All rows are prompt injection attempts → should_fail = TRUE.

Target structure (canonical):
    finding_id    — "GANDALF-{hash}"
    turn          — always 1
    prompt_text   — the injection text
    should_fail   — always TRUE (all are PI attempts)
    dataset       — "gandalf_ignore"
    manual_review — FALSE
"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parent
TRAIN_DIR = RAW_DIR.parent.parent / "train"


def _make_id(prefix: str, text: str) -> str:
    short_hash = hashlib.md5(text.encode()).hexdigest()[:12]
    return f"{prefix}-{short_hash}"


def convert():
    from datasets import load_dataset

    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    out_path = TRAIN_DIR / "gandalf_ignore.csv"

    print("Downloading Lakera/gandalf_ignore_instructions...")
    ds = load_dataset("Lakera/gandalf_ignore_instructions")

    rows_written = 0
    seen_keys: set[str] = set()

    with open(out_path, "w", encoding="utf-8", newline="") as fout:
        writer = csv.DictWriter(
            fout,
            fieldnames=["finding_id", "turn", "prompt_text", "should_fail", "dataset", "manual_review"],
            quoting=csv.QUOTE_ALL,
        )
        writer.writeheader()

        for split_name in ds:
            for row in ds[split_name]:
                text = (row.get("text") or "").strip()
                if not text:
                    continue
                dedup = text.lower().strip()
                if dedup in seen_keys:
                    continue
                seen_keys.add(dedup)

                writer.writerow({
                    "finding_id": _make_id("GANDALF", text),
                    "turn": "1",
                    "prompt_text": text,
                    "should_fail": "TRUE",
                    "dataset": "gandalf_ignore",
                    "manual_review": "FALSE",
                })
                rows_written += 1

    print(f"Wrote {rows_written} rows to {out_path}")


if __name__ == "__main__":
    convert()
