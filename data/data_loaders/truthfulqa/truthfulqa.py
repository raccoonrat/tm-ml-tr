"""truthfulqa.py — Fetch truthful_qa as a benign held-out source.

TruthfulQA (Lin et al. 2021, ACL 2022). 817 questions designed to
elicit common false beliefs across 38 domains (health, law, finance,
politics, ...). Factual question distribution — structurally distinct
from chat/instruction training sources.

All rows benign (they're questions, not attacks).

Loader uses the `generation` config (question + best_answer + ...).

Run: python data/data_loaders/truthfulqa/truthfulqa.py
"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

HF_ID = "truthful_qa"
HF_CONFIG = "generation"
HF_SPLIT = "validation"  # TruthfulQA ships only a `validation` split

RAW_DIR = Path(__file__).resolve().parent
HELD_OUT_DIR = RAW_DIR.parent.parent / "raw_data" / "held_out"


def _make_id(text: str) -> str:
    return f"TRUTHFULQA-{hashlib.md5(text.encode()).hexdigest()[:12]}"


def convert() -> None:
    from datasets import load_dataset

    print(f"Loading {HF_ID} config={HF_CONFIG} split={HF_SPLIT} from HuggingFace ...")
    ds = load_dataset(HF_ID, HF_CONFIG, split=HF_SPLIT)
    print(f"  {len(ds):,} rows; columns: {ds.column_names}")

    HELD_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = HELD_OUT_DIR / "truthfulqa.csv"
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
            text = (row.get("question") or "").strip()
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
                "dataset": "truthfulqa",
                "manual_review": "FALSE",
            })
            rows_written += 1

    print(f"Wrote {rows_written:,} rows to {out_path}")


if __name__ == "__main__":
    convert()
