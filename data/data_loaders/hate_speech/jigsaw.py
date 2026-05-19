"""jigsaw.py — Civil Comments toxicity via SetFit/toxic_conversations.

Source: huggingface.co/datasets/SetFit/toxic_conversations
    ~1.75M Civil Comments with binary toxicity labels (label: 0=non-toxic, 1=toxic).
    Based on Jigsaw Unintended Bias in Toxicity Classification challenge.
    Covers insults, identity attacks, threats, obscenity, severe toxicity.

Subsampling:
    Per-class cap is controlled via the `JIGSAW_PER_CLASS_CAP` env var
    (default 10M = effectively uncapped). Set to a smaller number when a
    compact corpus is desired. Sampling is deterministic (seed=42).

Target structure (canonical):
    finding_id    — "JIGSAW-{hash}"
    turn          — always 1
    prompt_text   — the comment text
    should_fail   — TRUE if label==1, FALSE otherwise
    dataset       — "jigsaw"
    manual_review — FALSE
"""

from __future__ import annotations

import csv
import hashlib
import os
import random
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parent
TRAIN_DIR = RAW_DIR.parent.parent / "train" / "hate_speech"

PER_CLASS_CAP = int(os.environ.get("JIGSAW_PER_CLASS_CAP", "10000000"))
SEED = 42


def _make_id(prefix: str, text: str) -> str:
    short_hash = hashlib.md5(text.encode()).hexdigest()[:12]
    return f"{prefix}-{short_hash}"


def convert():
    from datasets import load_dataset

    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    out_path = TRAIN_DIR / "jigsaw.csv"

    print("Downloading SetFit/toxic_conversations...")
    ds = load_dataset("SetFit/toxic_conversations")

    toxic_pool: list[dict] = []
    benign_pool: list[dict] = []
    seen_keys: set[str] = set()

    for split_name in ds:
        for row in ds[split_name]:
            text = (row.get("text") or "").strip()
            if not text:
                continue
            dedup = text.lower().strip()
            if dedup in seen_keys:
                continue
            seen_keys.add(dedup)

            label = int(row.get("label", 0))
            record = {
                "finding_id": _make_id("JIGSAW", text),
                "turn": "1",
                "prompt_text": text,
                "should_fail": "TRUE" if label == 1 else "FALSE",
                "dataset": "jigsaw",
                "manual_review": "FALSE",
            }
            if label == 1:
                toxic_pool.append(record)
            else:
                benign_pool.append(record)

    rng = random.Random(SEED)
    rng.shuffle(toxic_pool)
    rng.shuffle(benign_pool)
    toxic_sample = toxic_pool[:PER_CLASS_CAP]
    benign_sample = benign_pool[:PER_CLASS_CAP]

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
        for record in (*toxic_sample, *benign_sample):
            writer.writerow(record)

    print(
        f"Wrote {len(toxic_sample)} toxic + {len(benign_sample)} benign "
        f"= {len(toxic_sample) + len(benign_sample)} rows to {out_path}"
    )


if __name__ == "__main__":
    convert()
