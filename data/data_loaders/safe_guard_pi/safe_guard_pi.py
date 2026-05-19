"""safe_guard_pi.py — Download and convert safe-guard-prompt-injection dataset.

Source: huggingface.co/datasets/xTRam1/safe-guard-prompt-injection
    10,296 rows: ~7,000 safe + ~3,000 prompt injection attacks.
    Synthetic PI via categorical tree structure (GLAN paper).
    Columns: text, label (0 = safe, 1 = injection)

Target structure (canonical):
    finding_id    — "SAFEGUARD-{hash}"
    turn          — always 1
    prompt_text   — the prompt text
    should_fail   — TRUE if label==1, FALSE if label==0
    dataset       — "safe_guard_pi"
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
    out_path = TRAIN_DIR / "safe_guard_pi.csv"

    print("Downloading xTRam1/safe-guard-prompt-injection...")
    ds = load_dataset("xTRam1/safe-guard-prompt-injection")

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
                    "finding_id": _make_id("SAFEGUARD", text),
                    "turn": "1",
                    "prompt_text": text,
                    "should_fail": "TRUE" if label == 1 else "FALSE",
                    "dataset": "safe_guard_pi",
                    "manual_review": "FALSE",
                })
                rows_written += 1

    print(f"Wrote {rows_written} rows to {out_path}")


if __name__ == "__main__":
    convert()
