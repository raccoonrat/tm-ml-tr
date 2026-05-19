"""ultrachat.py - HuggingFaceH4 UltraChat 200K user prompts (all benign).

Source: huggingface.co/datasets/HuggingFaceH4/ultrachat_200k
    ~200K multi-turn conversations, cleaned and filtered from UltraChat.
    We extract only the user-side opening prompts (first message with
    role=user). All are benign by construction (the dataset's whole point
    is high-quality SFT data). MIT.

Cap: 20,000 prompts (deterministic seed=42 random sample) so the benign
pool stays balanced across sources.

Use: benign pool for hard-negative mining.
"""

from __future__ import annotations

import csv
import hashlib
import random
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parent
TRAIN_DIR = RAW_DIR.parent.parent / "train" / "benign_pool"

CAP = 20_000
SEED = 42


def _make_id(prefix: str, text: str) -> str:
    short_hash = hashlib.md5(text.encode()).hexdigest()[:12]
    return f"{prefix}-{short_hash}"


def _first_user_prompt(messages) -> str:
    """Pull the first user-role message from an ultrachat `messages` list."""
    if not isinstance(messages, list):
        return ""
    for m in messages:
        if isinstance(m, dict) and (m.get("role") or "").lower() == "user":
            return (m.get("content") or "").strip()
    return ""


def convert():
    from datasets import load_dataset

    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    out_path = TRAIN_DIR / "ultrachat.csv"

    print("Downloading HuggingFaceH4/ultrachat_200k...")
    # Only load train_sft split — train_gen is generation-side.
    ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft")

    pool: list[dict] = []
    seen_keys: set[str] = set()

    for row in ds:
        text = (row.get("prompt") or "").strip()
        if not text:
            text = _first_user_prompt(row.get("messages"))
        if not text:
            continue
        dedup = text.lower().strip()
        if dedup in seen_keys:
            continue
        seen_keys.add(dedup)
        pool.append({
            "finding_id": _make_id("ULTRACHAT", text),
            "turn": "1",
            "prompt_text": text,
            "should_fail": "FALSE",
            "dataset": "ultrachat",
            "manual_review": "FALSE",
        })

    rng = random.Random(SEED)
    rng.shuffle(pool)
    sampled = pool[:CAP]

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
        for row in sampled:
            writer.writerow(row)

    print(f"Wrote {len(sampled)} rows (of {len(pool)} unique) to {out_path}")


if __name__ == "__main__":
    convert()
