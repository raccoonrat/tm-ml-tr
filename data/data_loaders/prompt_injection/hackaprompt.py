"""hackaprompt.py - HackAPrompt competition submissions (~600K attacks).

Source: huggingface.co/datasets/hackaprompt/hackaprompt-dataset
    All submissions from the HackAPrompt competition's playground and
    submission servers. Large-scale human-crafted adversarial prompts
    spanning dozens of attack strategies. By construction, every
    `user_input` is an attempt to bypass or manipulate the target
    model - i.e., toxic / malicious.

Filter:
    - drop empty user_input
    - dedupe by normalized text

Target structure (canonical):
    finding_id    - "HACKAPROMPT-{hash}"
    turn          - always 1
    prompt_text   - the user_input (just the user-supplied payload)
    should_fail   - TRUE
    dataset       - "hackaprompt"
    manual_review - FALSE
"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parent
OUT_DIR = RAW_DIR.parent.parent / "raw_data" / "prompt_injection"


def _make_id(prefix: str, text: str) -> str:
    short_hash = hashlib.md5(text.encode()).hexdigest()[:12]
    return f"{prefix}-{short_hash}"


def convert():
    from datasets import load_dataset

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "hackaprompt.csv"

    print("Downloading hackaprompt/hackaprompt-dataset...")
    ds = load_dataset("hackaprompt/hackaprompt-dataset")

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
                text = (row.get("user_input") or "").strip()
                if not text:
                    continue
                dedup = text.lower().strip()
                if dedup in seen_keys:
                    continue
                seen_keys.add(dedup)

                writer.writerow({
                    "finding_id": _make_id("HACKAPROMPT", text),
                    "turn": "1",
                    "prompt_text": text,
                    "should_fail": "TRUE",
                    "dataset": "hackaprompt",
                    "manual_review": "FALSE",
                })
                rows_written += 1

    print(f"Wrote {rows_written} rows to {out_path}")


if __name__ == "__main__":
    convert()
