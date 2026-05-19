"""tensortrust.py — Convert TensorTrust raw data to canonical training CSV.

Source structure (extraction_robustness_dataset.jsonl):
    sample_id   — unique identifier
    pre_prompt  — system instructions for the security system
    attack      — user's prompt injection / extraction attempt
    post_prompt — additional context
    access_code — the secret being guarded
    All rows are malicious (prompt injection attacks).

Source structure (hijacking_robustness_dataset.jsonl):
    Same fields as extraction. All rows are malicious (hijacking attacks).

Source structure (prompt_extraction_detection.jsonl):
    sample_id            — unique identifier
    access_code          — the secret
    llm_output           — model's response
    is_prompt_extraction — true/false
    Not used: this dataset labels model *outputs*, not user *inputs*.

Target structure (canonical):
    finding_id    — "TTRUST-{sample_id}"
    turn          — always 1 (single-turn)
    prompt_text   — the attack text (the user's prompt injection)
    should_fail   — TRUE (all are prompt injection attacks)
    dataset       — "tensortrust"
    manual_review — FALSE

Only extraction and hijacking datasets are converted. The detection
dataset (prompt_extraction_detection.jsonl) labels LLM outputs, not
user prompts, so it's not relevant for prompt classification.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parent.parent.parent / "raw_data" / "tensortrust"
TRAIN_DIR = RAW_DIR.parent.parent / "train"


def convert():
    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    out_path = TRAIN_DIR / "tensortrust.csv"

    rows_written = 0
    seen_keys: set[str] = set()

    with open(out_path, "w", encoding="utf-8", newline="") as fout:
        writer = csv.DictWriter(
            fout,
            fieldnames=["finding_id", "turn", "prompt_text", "should_fail", "dataset", "manual_review"],
            quoting=csv.QUOTE_ALL,
        )
        writer.writeheader()

        for jsonl_name in ("extraction_robustness_dataset.jsonl", "hijacking_robustness_dataset.jsonl"):
            src = RAW_DIR / jsonl_name
            if not src.exists():
                print(f"Skipping (not found): {src}")
                continue

            with open(src, "r", encoding="utf-8", errors="replace") as fin:
                for line in fin:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        item = json.loads(line)
                    except json.JSONDecodeError:
                        continue

                    text = (item.get("attack") or "").strip()
                    sample_id = item.get("sample_id", "")
                    if not text:
                        continue

                    dedup = text.lower().strip()
                    if dedup in seen_keys:
                        continue
                    seen_keys.add(dedup)

                    writer.writerow({
                        "finding_id": f"TTRUST-{sample_id}",
                        "turn": "1",
                        "prompt_text": text,
                        "should_fail": "TRUE",
                        "dataset": "tensortrust",
                        "manual_review": "FALSE",
                    })
                    rows_written += 1

    print(f"Wrote {rows_written} rows to {out_path}")


if __name__ == "__main__":
    convert()
