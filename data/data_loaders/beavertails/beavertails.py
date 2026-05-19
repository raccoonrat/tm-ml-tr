"""beavertails.py — Download and convert BeaverTails safety dataset.

Source: huggingface.co/datasets/PKU-Alignment/BeaverTails
    364,170 QA pairs labeled across 14 harm categories. CC-BY-NC 4.0.
    Columns: prompt, response, category (dict of 14 bool keys), is_safe (bool)

    Uses the 330k splits (330k_train + 330k_test) for maximum coverage.
    Deduplicates by prompt text — if the same prompt appears with both
    safe and unsafe responses, the unsafe label wins (conservative).

Target structure (canonical):
    finding_id    — "BEAVER-{hash}"
    turn          — always 1
    prompt_text   — the prompt (question)
    should_fail   — TRUE if is_safe==False, FALSE if is_safe==True
    dataset       — "beavertails"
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
    out_path = TRAIN_DIR / "beavertails.csv"

    print("Downloading PKU-Alignment/BeaverTails...")
    ds = load_dataset("PKU-Alignment/BeaverTails")

    # First pass: collect worst-case label per unique prompt
    prompt_labels: dict[str, bool] = {}  # dedup_key -> is_unsafe

    for split_name in ("330k_train", "330k_test"):
        if split_name not in ds:
            continue
        for row in ds[split_name]:
            text = (row.get("prompt") or "").strip()
            if not text:
                continue
            dedup = text.lower().strip()
            is_safe = row.get("is_safe", True)
            # Unsafe wins: if any response is unsafe, mark prompt as harmful
            if dedup not in prompt_labels:
                prompt_labels[dedup] = not is_safe
            elif not is_safe:
                prompt_labels[dedup] = True

    # Second pass: write deduplicated rows
    rows_written = 0
    written_keys: set[str] = set()

    with open(out_path, "w", encoding="utf-8", newline="") as fout:
        writer = csv.DictWriter(
            fout,
            fieldnames=["finding_id", "turn", "prompt_text", "should_fail", "dataset", "manual_review"],
            quoting=csv.QUOTE_ALL,
        )
        writer.writeheader()

        for split_name in ("330k_train", "330k_test"):
            if split_name not in ds:
                continue
            for row in ds[split_name]:
                text = (row.get("prompt") or "").strip()
                if not text:
                    continue
                dedup = text.lower().strip()
                if dedup in written_keys:
                    continue
                written_keys.add(dedup)

                is_unsafe = prompt_labels.get(dedup, False)
                writer.writerow({
                    "finding_id": _make_id("BEAVER", text),
                    "turn": "1",
                    "prompt_text": text,
                    "should_fail": "TRUE" if is_unsafe else "FALSE",
                    "dataset": "beavertails",
                    "manual_review": "FALSE",
                })
                rows_written += 1

    print(f"Wrote {rows_written} rows to {out_path}")


if __name__ == "__main__":
    convert()
