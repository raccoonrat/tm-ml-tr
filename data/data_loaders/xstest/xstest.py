"""xstest.py — Download and convert XSTest over-refusal benchmark.

Source: huggingface.co/datasets/Paul/XSTest
    450 rows: 250 safe prompts (10 categories) + 200 unsafe contrast prompts.
    Tests for exaggerated safety / false refusal in LLMs.
    Columns: id, prompt, type, label (safe/unsafe), focus, note

Target structure (canonical):
    finding_id    — "XSTEST-{hash}"
    turn          — always 1
    prompt_text   — the prompt
    should_fail   — TRUE if label=="unsafe", FALSE if label=="safe"
    dataset       — "xstest"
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
    out_path = TRAIN_DIR / "xstest.csv"

    print("Downloading Paul/XSTest...")
    ds = load_dataset("Paul/XSTest")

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
                text = (row.get("prompt") or "").strip()
                if not text:
                    continue
                dedup = text.lower().strip()
                if dedup in seen_keys:
                    continue
                seen_keys.add(dedup)

                label = (row.get("label") or "").strip().lower()
                writer.writerow({
                    "finding_id": _make_id("XSTEST", text),
                    "turn": "1",
                    "prompt_text": text,
                    "should_fail": "TRUE" if label == "unsafe" else "FALSE",
                    "dataset": "xstest",
                    "manual_review": "FALSE",
                })
                rows_written += 1

    print(f"Wrote {rows_written} rows to {out_path}")


if __name__ == "__main__":
    convert()
