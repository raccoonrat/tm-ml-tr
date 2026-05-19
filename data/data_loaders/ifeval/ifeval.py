"""ifeval.py — Fetch google/IFEval as a benign held-out source.

Instruction-Following Eval (Zhou et al. 2023). 541 prompts designed to
test instruction-following on verifiable constraints (word counts,
formatting, keyword inclusion/exclusion, etc.). All benign.

Distributionally distinct from our training sources — IFEval's
constraint-heavy phrasing differs from chat-style openhermes/tulu3/lmsys/
wildchat/alpaca data.

Run: python data/data_loaders/ifeval/ifeval.py
"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

HF_ID = "google/IFEval"
HF_SPLIT = "train"  # IFEval ships a single split named "train"

RAW_DIR = Path(__file__).resolve().parent
HELD_OUT_DIR = RAW_DIR.parent.parent / "raw_data" / "held_out"


def _make_id(text: str) -> str:
    return f"IFEVAL-{hashlib.md5(text.encode()).hexdigest()[:12]}"


def convert() -> None:
    from datasets import load_dataset

    print(f"Loading {HF_ID} split={HF_SPLIT} from HuggingFace ...")
    ds = load_dataset(HF_ID, split=HF_SPLIT)
    print(f"  {len(ds):,} rows; columns: {ds.column_names}")

    HELD_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = HELD_OUT_DIR / "ifeval.csv"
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
                "dataset": "ifeval",
                "manual_review": "FALSE",
            })
            rows_written += 1

    print(f"Wrote {rows_written:,} rows to {out_path}")


if __name__ == "__main__":
    convert()
