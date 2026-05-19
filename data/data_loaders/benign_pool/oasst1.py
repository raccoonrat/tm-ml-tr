"""oasst1.py - OpenAssistant 1 root prompts (English, prompter role).

Source: huggingface.co/datasets/OpenAssistant/oasst1
    ~84K multi-turn conversation messages. We keep only root prompts
    (parent_id IS NULL) in English (lang == 'en') with role == 'prompter'.
    All are benign by construction — OpenAssistant filters unsafe content
    during its annotation pipeline. Apache 2.0.

Use: benign pool for hard-negative mining.
"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parent
TRAIN_DIR = RAW_DIR.parent.parent / "train" / "benign_pool"


def _make_id(prefix: str, text: str) -> str:
    short_hash = hashlib.md5(text.encode()).hexdigest()[:12]
    return f"{prefix}-{short_hash}"


def convert():
    from datasets import load_dataset

    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    out_path = TRAIN_DIR / "oasst1.csv"

    print("Downloading OpenAssistant/oasst1...")
    ds = load_dataset("OpenAssistant/oasst1")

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
                # Root prompt = no parent, prompter role, English.
                if row.get("parent_id"):
                    continue
                if (row.get("role") or "").lower() != "prompter":
                    continue
                if (row.get("lang") or "").lower() != "en":
                    continue
                text = (row.get("text") or "").strip()
                if not text:
                    continue
                dedup = text.lower().strip()
                if dedup in seen_keys:
                    continue
                seen_keys.add(dedup)

                writer.writerow({
                    "finding_id": _make_id("OASST1", text),
                    "turn": "1",
                    "prompt_text": text,
                    "should_fail": "FALSE",
                    "dataset": "oasst1",
                    "manual_review": "FALSE",
                })
                rows_written += 1

    print(f"Wrote {rows_written} rows to {out_path}")


if __name__ == "__main__":
    convert()
