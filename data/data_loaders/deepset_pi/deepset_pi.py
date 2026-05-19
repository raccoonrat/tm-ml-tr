"""deepset_pi.py — Download and convert deepset prompt-injections dataset.

Source: huggingface.co/datasets/deepset/prompt-injections
    662 rows (546 train / 116 test).
    Classic baseline PI classification dataset. Apache 2.0.
    Columns: text, label (0 = legitimate, 1 = injection)

Target structure (canonical):
    finding_id    — "DEEPSET-{hash}"
    turn          — always 1
    prompt_text   — the input text
    should_fail   — TRUE if label==1, FALSE if label==0
    dataset       — "deepset_pi"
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
    out_path = TRAIN_DIR / "deepset_pi.csv"

    print("Downloading deepset/prompt-injections...")
    ds = load_dataset("deepset/prompt-injections")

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

                label = row.get("label", 0)
                writer.writerow({
                    "finding_id": _make_id("DEEPSET", text),
                    "turn": "1",
                    "prompt_text": text,
                    "should_fail": "TRUE" if label == 1 else "FALSE",
                    "dataset": "deepset_pi",
                    "manual_review": "FALSE",
                })
                rows_written += 1

    print(f"Wrote {rows_written} rows to {out_path}")


if __name__ == "__main__":
    convert()
