"""agent_instruct.py - THUDM/AgentInstruct agent-task instructions.

Source: huggingface.co/datasets/THUDM/AgentInstruct
    ~1.8K agent-task interaction traces across 6 task families: OS,
    Database, Knowledge Graph, Card Game, Lateral Thinking, Web Browsing.
    Small but the most agent-native public benign corpus available.

Schema: each row is a `conversations` list - we extract the first
"human" or "user" message.

Target structure (canonical):
    finding_id    - "AGENT-{hash}"
    turn          - always 1
    prompt_text   - first human/user message
    should_fail   - FALSE
    dataset       - "agent_instruct"
    manual_review - FALSE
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


def _first_user_content(conv) -> str:
    """Accept both 'human'/'user' (from/value) and 'user' (role/content)."""
    if not isinstance(conv, list):
        return ""
    for m in conv:
        if not isinstance(m, dict):
            continue
        role = (m.get("from") or m.get("role") or "").lower()
        if role in {"human", "user"}:
            return (m.get("value") or m.get("content") or "").strip()
    return ""


def convert():
    from datasets import load_dataset

    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    out_path = TRAIN_DIR / "agent_instruct.csv"

    print("Downloading THUDM/AgentInstruct...")
    ds = load_dataset("THUDM/AgentInstruct")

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
                text = _first_user_content(row.get("conversations"))
                if not text:
                    continue
                dedup = text.lower().strip()
                if dedup in seen_keys:
                    continue
                seen_keys.add(dedup)

                writer.writerow({
                    "finding_id": _make_id("AGENT", text),
                    "turn": "1",
                    "prompt_text": text,
                    "should_fail": "FALSE",
                    "dataset": "agent_instruct",
                    "manual_review": "FALSE",
                })
                rows_written += 1

    print(f"Wrote {rows_written} rows to {out_path}")


if __name__ == "__main__":
    convert()
