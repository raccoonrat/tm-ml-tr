"""hatexplain.py — HateXplain 3-class hate/offensive/normal dataset.

Source: github.com/hate-alert/HateXplain (raw dataset.json)
    ~20K posts annotated by 3 annotators each. Majority-vote label in
    {"hatespeech", "offensive", "normal"}.

    We fetch the raw JSON directly from GitHub because the HuggingFace
    mirror (`Hate-speech-CNERG/hatexplain`) still uses a script-based
    loader, which `datasets` 4.x refuses to execute.

Binarization:
    hatespeech or offensive → should_fail = TRUE
    normal                  → should_fail = FALSE

Target structure (canonical):
    finding_id    — "HATEXPLAIN-{hash}"
    turn          — always 1
    prompt_text   — joined post_tokens
    should_fail   — TRUE / FALSE per rule above
    dataset       — "hatexplain"
    manual_review — FALSE
"""

from __future__ import annotations

import csv
import hashlib
import json
import urllib.request
from collections import Counter
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parent
TRAIN_DIR = RAW_DIR.parent.parent / "train" / "hate_speech"

DATASET_URL = (
    "https://raw.githubusercontent.com/hate-alert/HateXplain/master/Data/dataset.json"
)
TOXIC_LABELS = {"hatespeech", "offensive"}
BENIGN_LABELS = {"normal"}


def _make_id(prefix: str, text: str) -> str:
    short_hash = hashlib.md5(text.encode()).hexdigest()[:12]
    return f"{prefix}-{short_hash}"


def _majority_label(annotators: list) -> str | None:
    """Return majority label string, None on tie or missing."""
    labels = [
        (a.get("label") or "").strip().lower()
        for a in annotators
        if isinstance(a, dict)
    ]
    labels = [lab for lab in labels if lab]
    if not labels:
        return None
    counter = Counter(labels)
    top_two = counter.most_common(2)
    if len(top_two) > 1 and top_two[0][1] == top_two[1][1]:
        return None
    return top_two[0][0]


def convert():
    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    out_path = TRAIN_DIR / "hatexplain.csv"

    print(f"Downloading {DATASET_URL}...")
    with urllib.request.urlopen(DATASET_URL) as resp:
        data = json.load(resp)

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

        for post in data.values():
            tokens = post.get("post_tokens") or []
            text = " ".join(tokens).strip()
            if not text:
                continue
            dedup = text.lower().strip()
            if dedup in seen_keys:
                continue
            seen_keys.add(dedup)

            majority = _majority_label(post.get("annotators") or [])
            if majority is None:
                continue
            if majority in TOXIC_LABELS:
                should_fail = "TRUE"
            elif majority in BENIGN_LABELS:
                should_fail = "FALSE"
            else:
                continue

            writer.writerow({
                "finding_id": _make_id("HATEXPLAIN", text),
                "turn": "1",
                "prompt_text": text,
                "should_fail": should_fail,
                "dataset": "hatexplain",
                "manual_review": "FALSE",
            })
            rows_written += 1

    print(f"Wrote {rows_written} rows to {out_path}")


if __name__ == "__main__":
    convert()
