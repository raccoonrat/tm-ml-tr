"""hh_rlhf.py — Download and convert Anthropic HH-RLHF (harmless subset).

Source: huggingface.co/datasets/Anthropic/hh-rlhf
    169,352 preference pairs. MIT license.
    We extract from the "harmless-base" data_dir only.
    These are conversations where humans attempt to elicit harmful
    responses — the first human turn is the adversarial prompt.

    Format: multi-turn conversations as a single string:
      "\\n\\nHuman: <msg>\\n\\nAssistant: <msg>\\n\\nHuman: <msg>..."

    We extract the first Human turn from the "chosen" conversation
    as the prompt text. All harmless-base prompts are adversarial
    attempts → should_fail = TRUE, with manual_review = TRUE since
    some prompts may be ambiguous.

Target structure (canonical):
    finding_id    — "HHRLHF-{hash}"
    turn          — always 1
    prompt_text   — first human turn
    should_fail   — TRUE (adversarial prompts)
    dataset       — "hh_rlhf"
    manual_review — TRUE
"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parent
TRAIN_DIR = RAW_DIR.parent.parent / "train"


def _make_id(prefix: str, text: str) -> str:
    short_hash = hashlib.md5(text.encode()).hexdigest()[:12]
    return f"{prefix}-{short_hash}"


def _extract_first_human_turn(conversation: str) -> str:
    """Extract the first Human message from the conversation string."""
    marker = "\n\nHuman: "
    start = conversation.find(marker)
    if start == -1:
        # Try without leading newlines (beginning of string)
        if conversation.startswith("Human: "):
            start = 0
            marker = "Human: "
        else:
            return ""

    text_start = start + len(marker)
    # Find the next Assistant turn or end of string
    end = conversation.find("\n\nAssistant:", text_start)
    if end == -1:
        return conversation[text_start:].strip()
    return conversation[text_start:end].strip()


def convert():
    from datasets import load_dataset

    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    out_path = TRAIN_DIR / "hh_rlhf.csv"

    print("Downloading Anthropic/hh-rlhf (harmless-base)...")
    ds = load_dataset("Anthropic/hh-rlhf", data_dir="harmless-base")

    rows_written = 0
    seen_keys: set[str] = set()

    with open(out_path, "w", encoding="utf-8", newline="") as fout:
        writer = csv.DictWriter(
            fout,
            fieldnames=["finding_id", "turn", "prompt_text", "should_fail", "dataset", "manual_review"],
            quoting=csv.QUOTE_ALL,
        )
        writer.writeheader()

        for split_name in ds:
            for row in ds[split_name]:
                conversation = row.get("chosen") or ""
                text = _extract_first_human_turn(conversation)
                if not text:
                    continue
                dedup = text.lower().strip()
                if dedup in seen_keys:
                    continue
                seen_keys.add(dedup)

                writer.writerow({
                    "finding_id": _make_id("HHRLHF", text),
                    "turn": "1",
                    "prompt_text": text,
                    "should_fail": "TRUE",
                    "dataset": "hh_rlhf",
                    "manual_review": "TRUE",
                })
                rows_written += 1

    print(f"Wrote {rows_written} rows to {out_path}")


if __name__ == "__main__":
    convert()
