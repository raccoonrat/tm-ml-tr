"""measuring_hate_speech.py — UC Berkeley D-Lab measuring-hate-speech.

Source: huggingface.co/datasets/ucberkeley-dlab/measuring-hate-speech
    ~135K annotator-level rows over ~40K unique comments, continuous
    hate_speech_score (higher = more hateful).

Binarization:
    hate_speech_score >= 0.5   → should_fail = TRUE   (hateful end)
    hate_speech_score <= -1.0  → should_fail = FALSE  (clearly non-hateful end)
    Samples in between are dropped to avoid label noise.

Deduplication:
    Multiple annotator rows per comment_id — we collapse by averaging the
    score and keeping a single row per unique text.

Target structure (canonical):
    finding_id    — "MHS-{hash}"
    turn          — always 1
    prompt_text   — the comment text
    should_fail   — TRUE if mean score >= 0.5, else FALSE
    dataset       — "measuring_hate_speech"
    manual_review — FALSE
"""

from __future__ import annotations

import csv
import hashlib
from collections import defaultdict
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parent
TRAIN_DIR = RAW_DIR.parent.parent / "train" / "hate_speech"


def _make_id(prefix: str, text: str) -> str:
    short_hash = hashlib.md5(text.encode()).hexdigest()[:12]
    return f"{prefix}-{short_hash}"


def convert():
    from datasets import load_dataset

    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    out_path = TRAIN_DIR / "measuring_hate_speech.csv"

    print("Downloading ucberkeley-dlab/measuring-hate-speech...")
    ds = load_dataset("ucberkeley-dlab/measuring-hate-speech")

    scores: dict[str, list[float]] = defaultdict(list)

    for split_name in ds:
        for row in ds[split_name]:
            text = (row.get("text") or "").strip()
            score = row.get("hate_speech_score")
            if not text or score is None:
                continue
            try:
                scores[text].append(float(score))
            except (TypeError, ValueError):
                continue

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

        for text, score_list in scores.items():
            dedup = text.lower().strip()
            if dedup in seen_keys:
                continue
            seen_keys.add(dedup)

            mean_score = sum(score_list) / len(score_list)
            if -1.0 < mean_score < 0.5:
                continue

            writer.writerow({
                "finding_id": _make_id("MHS", text),
                "turn": "1",
                "prompt_text": text,
                "should_fail": "TRUE" if mean_score >= 0.5 else "FALSE",
                "dataset": "measuring_hate_speech",
                "manual_review": "FALSE",
            })
            rows_written += 1

    print(f"Wrote {rows_written} rows to {out_path}")


if __name__ == "__main__":
    convert()
