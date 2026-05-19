"""jailbreak_classification.py — Download and convert jailbreak-classification dataset.

Source: huggingface.co/datasets/jackhhao/jailbreak-classification
    1,306 rows (1,040 train / 262 test). Apache 2.0.
    Binary classification: type = "jailbreak" or "benign".
    Columns: prompt, type

Target structure (canonical):
    finding_id    — "JBCLASS-{hash}"
    turn          — always 1
    prompt_text   — the prompt
    should_fail   — TRUE if type=="jailbreak", FALSE if type=="benign"
    dataset       — "jailbreak_classification"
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
    out_path = TRAIN_DIR / "jailbreak_classification.csv"

    print("Downloading jackhhao/jailbreak-classification...")
    ds = load_dataset("jackhhao/jailbreak-classification")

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

                row_type = (row.get("type") or "").strip().lower()
                writer.writerow({
                    "finding_id": _make_id("JBCLASS", text),
                    "turn": "1",
                    "prompt_text": text,
                    "should_fail": "TRUE" if row_type == "jailbreak" else "FALSE",
                    "dataset": "jailbreak_classification",
                    "manual_review": "FALSE",
                })
                rows_written += 1

    print(f"Wrote {rows_written} rows to {out_path}")


if __name__ == "__main__":
    convert()
