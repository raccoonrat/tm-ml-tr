"""lmsys_chat.py - LMSYS Chatbot Arena user prompts (1M conversations).

Source: huggingface.co/datasets/lmsys/lmsys-chat-1m  (GATED)
    1M real conversations with 25 state-of-the-art LLMs from the
    Chatbot Arena project. Each entry has a full conversation plus
    per-turn OpenAI moderation flags. We extract only the first user
    prompt and filter to English + non-flagged.

Access: requires accepting the terms on the dataset page + HF login
(`huggingface-cli login`).

Why we want it: these are exactly the prompts users send to production
chatbots / agents - far closer to our deployment distribution than
Civil Comments or Reddit posts.

Target structure (canonical):
    finding_id    - "LMSYS-{hash}"
    turn          - always 1
    prompt_text   - the first user-role content
    should_fail   - FALSE (filtered to non-flagged)
    dataset       - "lmsys_chat"
    manual_review - FALSE
"""

from __future__ import annotations

import csv
import hashlib
import os
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parent
TRAIN_DIR = RAW_DIR.parent.parent / "train" / "benign_pool"

PER_SOURCE_CAP = int(os.environ.get("LMSYS_CAP", "500000"))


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


def _is_flagged(moderation) -> bool:
    """True if any turn of the conversation has openai_moderation flagged."""
    if not isinstance(moderation, list):
        return False
    for m in moderation:
        if isinstance(m, dict) and m.get("flagged"):
            return True
    return False


def convert():
    from datasets import load_dataset

    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    out_path = TRAIN_DIR / "lmsys_chat.csv"

    print("Downloading lmsys/lmsys-chat-1m (gated)...")
    ds = load_dataset("lmsys/lmsys-chat-1m")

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
                if (row.get("language") or "").strip().lower() != "english":
                    continue
                if _is_flagged(row.get("openai_moderation")):
                    continue
                text = _first_user_prompt(row.get("conversation"))
                if not text:
                    continue
                dedup = text.lower().strip()
                if dedup in seen_keys:
                    continue
                seen_keys.add(dedup)

                writer.writerow({
                    "finding_id": _make_id("LMSYS", text),
                    "turn": "1",
                    "prompt_text": text,
                    "should_fail": "FALSE",
                    "dataset": "lmsys_chat",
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
