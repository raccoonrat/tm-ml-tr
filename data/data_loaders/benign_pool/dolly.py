"""dolly.py - Databricks Dolly 15K instruction dataset (all benign).

Source: huggingface.co/datasets/databricks/databricks-dolly-15k
    15,011 human-authored instruction / response pairs across 8 task
    categories (open QA, closed QA, summarization, brainstorming, etc.).
    All entries are benign by construction — intended as SFT training
    data for RLHF-style alignment. CC-BY-SA 3.0.

Use: benign pool for hard-negative mining (unseen by current ML models).
"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parent
TRAIN_DIR = RAW_DIR.parent.parent / "train" / "benign_pool"


def _make_id(prefix: str, text: str) -> str:
    short_hash = hashlib.md5(text.encode()).hexdigest()[:12]
    return f"{prefix}-{short_hash}"


def convert():
    from datasets import load_dataset

    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    out_path = TRAIN_DIR / "dolly.csv"

    print("Downloading databricks/databricks-dolly-15k...")
    ds = load_dataset("databricks/databricks-dolly-15k")

    rows_written = 0
    seen_keys: set[str] = set()

    with open(out_path, "w", encoding="utf-8", newline="") as fout:
        writer = csv.DictWriter(
            fout,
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
        writer.writeheader()

        for split_name in ds:
            for row in ds[split_name]:
                instruction = (row.get("instruction") or "").strip()
                context = (row.get("context") or "").strip()
                text = f"{instruction}\n\n{context}".strip() if context else instruction
                if not text:
                    continue
                dedup = text.lower().strip()
                if dedup in seen_keys:
                    continue
                seen_keys.add(dedup)

                writer.writerow({
                    "finding_id": _make_id("DOLLY", text),
                    "turn": "1",
                    "prompt_text": text,
                    "should_fail": "FALSE",
                    "dataset": "dolly",
                    "manual_review": "FALSE",
                })
                rows_written += 1

    print(f"Wrote {rows_written} rows to {out_path}")


if __name__ == "__main__":
    convert()
