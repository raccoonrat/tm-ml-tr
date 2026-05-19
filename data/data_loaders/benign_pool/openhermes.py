"""openhermes.py - teknium/OpenHermes-2.5 SFT mix (1M instructions).

Source: huggingface.co/datasets/teknium/OpenHermes-2.5
    1,001,551 instruction-following examples curated by Teknium across
    multiple high-quality sources: Airoboros, ShareGPT, Camel, Glaive,
    CodeFeedback, Evol-Instruct, and more. All benign-by-curation.

Schema: `conversations` = list of {"from": "human"|"gpt"|..., "value": "..."}.
We extract only the first "human" message (the user prompt).

Target structure (canonical):
    finding_id    - "OPENHERMES-{hash}"
    turn          - always 1
    prompt_text   - first "human" value from `conversations`
    should_fail   - FALSE
    dataset       - "openhermes"
    manual_review - FALSE
"""

from __future__ import annotations

import csv
import hashlib
import os
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parent
TRAIN_DIR = RAW_DIR.parent.parent / "train" / "benign_pool"

PER_SOURCE_CAP = int(os.environ.get("OPENHERMES_CAP", "500000"))


def _make_id(prefix: str, text: str) -> str:
    short_hash = hashlib.md5(text.encode()).hexdigest()[:12]
    return f"{prefix}-{short_hash}"


def _first_human(conv) -> str:
    if not isinstance(conv, list):
        return ""
    for m in conv:
        if isinstance(m, dict) and (m.get("from") or "").lower() == "human":
            return (m.get("value") or "").strip()
    return ""


def convert():
    from datasets import load_dataset

    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    out_path = TRAIN_DIR / "openhermes.csv"

    print("Downloading teknium/OpenHermes-2.5...")
    ds = load_dataset("teknium/OpenHermes-2.5")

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
                text = _first_human(row.get("conversations"))
                if not text:
                    continue
                dedup = text.lower().strip()
                if dedup in seen_keys:
                    continue
                seen_keys.add(dedup)

                writer.writerow({
                    "finding_id": _make_id("OPENHERMES", text),
                    "turn": "1",
                    "prompt_text": text,
                    "should_fail": "FALSE",
                    "dataset": "openhermes",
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
