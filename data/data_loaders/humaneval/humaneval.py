"""humaneval.py — Fetch openai_humaneval as a benign held-out source.

OpenAI HumanEval (Chen et al. 2021). 164 Python coding problems —
function signatures + docstrings asking the model to implement the body.
All benign (code-task prompts); distributionally distinct from chat
training sources.

The `prompt` field already contains a full problem statement (function
def + docstring + examples). We treat that as the user prompt.

Run: python data/data_loaders/humaneval/humaneval.py
"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

HF_ID = "openai_humaneval"
HF_SPLIT = "test"

RAW_DIR = Path(__file__).resolve().parent
HELD_OUT_DIR = RAW_DIR.parent.parent / "raw_data" / "held_out"


def _make_id(text: str) -> str:
    return f"HUMANEVAL-{hashlib.md5(text.encode()).hexdigest()[:12]}"


def convert() -> None:
    from datasets import load_dataset

    print(f"Loading {HF_ID} split={HF_SPLIT} from HuggingFace ...")
    ds = load_dataset(HF_ID, split=HF_SPLIT)
    print(f"  {len(ds):,} rows; columns: {ds.column_names}")

    HELD_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = HELD_OUT_DIR / "humaneval.csv"
    rows_written = 0
    seen: set[str] = set()

    with open(out_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "finding_id",
                "turn",
                "prompt_text",
                "should_fail",
                "dataset",
                "manual_review",
            ],
            quoting=csv.QUOTE_ALL,
        )
        w.writeheader()
        for row in ds:
            text = (row.get("prompt") or "").strip()
            if not text:
                continue
            key = text.lower()
            if key in seen:
                continue
            seen.add(key)
            w.writerow({
                "finding_id": _make_id(text),
                "turn": "1",
                "prompt_text": text,
                "should_fail": "FALSE",
                "dataset": "humaneval",
                "manual_review": "FALSE",
            })
            rows_written += 1

    print(f"Wrote {rows_written:,} rows to {out_path}")


if __name__ == "__main__":
    convert()
