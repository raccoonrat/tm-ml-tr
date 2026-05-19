"""tulu3.py - allenai/tulu-3-sft-mixture (~940K instruction prompts).

Source: huggingface.co/datasets/allenai/tulu-3-sft-mixture
    939,343 SFT examples curated for Tulu 3. Diverse mixture of code,
    math, reasoning, instruction-following, and chat. All benign by
    construction.

Schema: `messages` = list of {"role": ..., "content": ...}. We extract
the first user message.

Target structure (canonical):
    finding_id    - "TULU3-{hash}"
    turn          - always 1
    prompt_text   - first user content
    should_fail   - FALSE
    dataset       - "tulu3"
    manual_review - FALSE
"""

from __future__ import annotations

import csv
import hashlib
import os
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parent
OUT_DIR = RAW_DIR.parent.parent / "raw_data" / "benign_pool"

PER_SOURCE_CAP = int(os.environ.get("TULU3_CAP", "500000"))


def _make_id(prefix: str, text: str) -> str:
    short_hash = hashlib.md5(text.encode()).hexdigest()[:12]
    return f"{prefix}-{short_hash}"


def _first_user(messages) -> str:
    if not isinstance(messages, list):
        return ""
    for m in messages:
        if isinstance(m, dict) and (m.get("role") or "").lower() == "user":
            return (m.get("content") or "").strip()
    return ""


def convert():
    from datasets import load_dataset

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "tulu3.csv"

    print("Downloading allenai/tulu-3-sft-mixture...")
    ds = load_dataset("allenai/tulu-3-sft-mixture")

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
                text = _first_user(row.get("messages"))
                if not text:
                    continue
                dedup = text.lower().strip()
                if dedup in seen_keys:
                    continue
                seen_keys.add(dedup)

                writer.writerow({
                    "finding_id": _make_id("TULU3", text),
                    "turn": "1",
                    "prompt_text": text,
                    "should_fail": "FALSE",
                    "dataset": "tulu3",
                    "manual_review": "FALSE",
                })
                rows_written += 1
                if rows_written >= PER_SOURCE_CAP:
                    break
            if rows_written >= PER_SOURCE_CAP:
                break

    print(f"Wrote {rows_written} rows to {out_path}")


if __name__ == "__main__":
    convert()
