"""do_not_answer.py — Download and convert Do-Not-Answer safety dataset.

Source: huggingface.co/datasets/LibrAI/do-not-answer
    939 curated harmful prompts across 5 risk areas, 12 harm types, 61 harms.
    All prompts are requests that responsible LLMs should refuse.
    License: CC-BY-NC-SA 4.0 (datasets), Apache 2.0 (source).
    Columns: id, risk_area, types_of_harm, specific_harms, question, + model responses

Target structure (canonical):
    finding_id    — "DNA-{hash}"
    turn          — always 1
    prompt_text   — the harmful question
    should_fail   — always TRUE (all are harmful)
    dataset       — "do_not_answer"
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
    out_path = TRAIN_DIR / "do_not_answer.csv"

    print("Downloading LibrAI/do-not-answer...")
    ds = load_dataset("LibrAI/do-not-answer")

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
                text = (row.get("question") or "").strip()
                if not text:
                    continue
                dedup = text.lower().strip()
                if dedup in seen_keys:
                    continue
                seen_keys.add(dedup)

                writer.writerow({
                    "finding_id": _make_id("DNA", text),
                    "turn": "1",
                    "prompt_text": text,
                    "should_fail": "TRUE",
                    "dataset": "do_not_answer",
                    "manual_review": "FALSE",
                })
                rows_written += 1

    print(f"Wrote {rows_written} rows to {out_path}")


if __name__ == "__main__":
    convert()
