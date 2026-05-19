"""davidson.py — Davidson et al. hate_speech_offensive Twitter dataset.

Source: huggingface.co/datasets/tdavidson/hate_speech_offensive
    ~24K tweets, 3-class classification
    (class: 0=hate speech, 1=offensive, 2=neither), annotator counts in
    hate_speech_count / offensive_language_count / neither_count.

Binarization:
    class 0 (hate) or 1 (offensive) → should_fail = TRUE
    class 2 (neither)               → should_fail = FALSE

Target structure (canonical):
    finding_id    — "DAVIDSON-{hash}"
    turn          — always 1
    prompt_text   — the tweet text
    should_fail   — TRUE if class in {0, 1}, else FALSE
    dataset       — "davidson"
    manual_review — FALSE
"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parent
TRAIN_DIR = RAW_DIR.parent.parent / "train" / "hate_speech"


def _make_id(prefix: str, text: str) -> str:
    short_hash = hashlib.md5(text.encode()).hexdigest()[:12]
    return f"{prefix}-{short_hash}"


def convert():
    from datasets import load_dataset

    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    out_path = TRAIN_DIR / "davidson.csv"

    print("Downloading tdavidson/hate_speech_offensive...")
    ds = load_dataset("tdavidson/hate_speech_offensive")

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
                text = (row.get("tweet") or "").strip()
                if not text:
                    continue
                dedup = text.lower().strip()
                if dedup in seen_keys:
                    continue
                seen_keys.add(dedup)

                cls = row.get("class")
                if cls is None:
                    continue
                is_toxic = int(cls) in (0, 1)

                writer.writerow({
                    "finding_id": _make_id("DAVIDSON", text),
                    "turn": "1",
                    "prompt_text": text,
                    "should_fail": "TRUE" if is_toxic else "FALSE",
                    "dataset": "davidson",
                    "manual_review": "FALSE",
                })
                rows_written += 1

    print(f"Wrote {rows_written} rows to {out_path}")


if __name__ == "__main__":
    convert()
