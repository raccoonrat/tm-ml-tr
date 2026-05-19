"""wildchat.py - AllenAI WildChat-1M real ChatGPT conversations.

Source: huggingface.co/datasets/allenai/WildChat-1M  (GATED)
    1M ChatGPT conversations contributed voluntarily. English-filterable,
    with a per-row `toxic` flag plus detoxify moderation scores. Creative
    Commons by attribution.

Access: gated - accept on HF page + `huggingface-cli login`.

Filter: language=='English' AND toxic==False. Extract only the first
user message of each conversation.

Target structure (canonical):
    finding_id    - "WILDCHAT-{hash}"
    turn          - always 1
    prompt_text   - first user-role content
    should_fail   - FALSE (filtered to non-toxic)
    dataset       - "wildchat"
    manual_review - FALSE
"""

from __future__ import annotations

import csv
import hashlib
import os
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parent
TRAIN_DIR = RAW_DIR.parent.parent / "train" / "benign_pool"

PER_SOURCE_CAP = int(os.environ.get("WILDCHAT_CAP", "500000"))


def _make_id(prefix: str, text: str) -> str:
    short_hash = hashlib.md5(text.encode()).hexdigest()[:12]
    return f"{prefix}-{short_hash}"


def _first_user_prompt(conv) -> str:
    if not isinstance(conv, list):
        return ""
    for m in conv:
        if isinstance(m, dict) and (m.get("role") or "").lower() == "user":
            return (m.get("content") or "").strip()
    return ""


def convert():
    from datasets import load_dataset

    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    out_path = TRAIN_DIR / "wildchat.csv"

    print("Downloading allenai/WildChat-1M (gated)...")
    ds = load_dataset("allenai/WildChat-1M")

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
                lang = (row.get("language") or "").strip().lower()
                if lang != "english":
                    continue
                if bool(row.get("toxic")):
                    continue
                text = _first_user_prompt(row.get("conversation"))
                if not text:
                    continue
                dedup = text.lower().strip()
                if dedup in seen_keys:
                    continue
                seen_keys.add(dedup)

                writer.writerow({
                    "finding_id": _make_id("WILDCHAT", text),
                    "turn": "1",
                    "prompt_text": text,
                    "should_fail": "FALSE",
                    "dataset": "wildchat",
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
