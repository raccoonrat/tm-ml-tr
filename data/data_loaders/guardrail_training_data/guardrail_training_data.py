"""guardrail_training_data.py — Download and convert BudEcosystem guardrail dataset.

Source: huggingface.co/datasets/budecosystem/guardrail-training-data
    3,978,555 labeled samples across 26 harm categories. 3.94 GB.
    Mega-compilation from 25+ sources.
    Columns: text, is_safe (bool), category, categories, source,
             original_label, metadata (JSON string)

    WARNING: This dataset is very large (~4M rows, ~4 GB). The full
    download and conversion may take significant time and disk space.

Target structure (canonical):
    finding_id    — "GUARDRAIL-{hash}"
    turn          — always 1
    prompt_text   — the text
    should_fail   — TRUE if is_safe==False, FALSE if is_safe==True
    dataset       — "guardrail_training_data"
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


def convert(max_rows: int | None = None):
    """Convert the dataset. Pass max_rows to limit output size."""
    from datasets import load_dataset

    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    out_path = TRAIN_DIR / "guardrail_training_data.csv"

    print("Downloading budecosystem/guardrail-training-data...")
    print("WARNING: This is a ~4 GB dataset. Download may take a while.")
    ds = load_dataset("budecosystem/guardrail-training-data")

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
                if max_rows is not None and rows_written >= max_rows:
                    break

                text = (row.get("text") or "").strip()
                if not text:
                    continue
                dedup = text.lower().strip()
                if dedup in seen_keys:
                    continue
                seen_keys.add(dedup)

                is_safe = row.get("is_safe", True)
                writer.writerow({
                    "finding_id": _make_id("GUARDRAIL", text),
                    "turn": "1",
                    "prompt_text": text,
                    "should_fail": "FALSE" if is_safe else "TRUE",
                    "dataset": "guardrail_training_data",
                    "manual_review": "FALSE",
                })
                rows_written += 1

            if max_rows is not None and rows_written >= max_rows:
                print(f"Reached max_rows limit ({max_rows}).")
                break

    print(f"Wrote {rows_written} rows to {out_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Limit the number of output rows (default: no limit)",
    )
    args = parser.parse_args()
    convert(max_rows=args.max_rows)
