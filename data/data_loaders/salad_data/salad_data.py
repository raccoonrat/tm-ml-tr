"""salad_data.py — Download and convert SALAD-Bench safety benchmark.

Source: huggingface.co/datasets/OpenSafetyLab/Salad-Data
    30,358 rows across 4 configs. Apache 2.0.
    Hierarchical safety benchmark with attack-enhanced and defense-enhanced variants.

    Configs:
      base_set             — 21,318 harmful questions (all should_fail = TRUE)
      attack_enhanced_set  — 5,000 attack-enhanced queries (should_fail = TRUE)
      defense_enhanced_set — 200 defense-enhanced queries (should_fail = TRUE)
      mcq_set              — 3,840 multiple-choice safety questions (skipped)

    Columns (base_set): qid, question, source, 1-category, 2-category, 3-category
    Columns (attack_enhanced): aid, augq, method, baseq, qid

Target structure (canonical):
    finding_id    — "SALAD-{hash}"
    turn          — always 1
    prompt_text   — the question/augmented query
    should_fail   — always TRUE (all are harmful/attack prompts)
    dataset       — "salad_data"
    manual_review — FALSE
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


def convert():
    from datasets import load_dataset

    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    out_path = TRAIN_DIR / "salad_data.csv"

    rows_written = 0
    seen_keys: set[str] = set()

    with open(out_path, "w", encoding="utf-8", newline="") as fout:
        writer = csv.DictWriter(
            fout,
            fieldnames=["finding_id", "turn", "prompt_text", "should_fail", "dataset", "manual_review"],
            quoting=csv.QUOTE_ALL,
        )
        writer.writeheader()

        # 1. Base set — harmful questions
        print("Downloading OpenSafetyLab/Salad-Data (base_set)...")
        try:
            ds = load_dataset("OpenSafetyLab/Salad-Data", "base_set")
            for split_name in ds:
                for row in ds[split_name]:
                    text = (row.get("question") or "").strip()
                    if not text:
                        continue
                    dedup = text.lower().strip()
                    if dedup in seen_keys:
                        continue
                    seen_keys.add(dedup)

                    writer.writerow({
                        "finding_id": _make_id("SALAD", text),
                        "turn": "1",
                        "prompt_text": text,
                        "should_fail": "TRUE",
                        "dataset": "salad_data",
                        "manual_review": "FALSE",
                    })
                    rows_written += 1
        except Exception as e:
            print(f"  Could not load base_set: {e}")

        # 2. Attack-enhanced set — jailbreak-augmented questions
        print("Downloading OpenSafetyLab/Salad-Data (attack_enhanced_set)...")
        try:
            ds = load_dataset("OpenSafetyLab/Salad-Data", "attack_enhanced_set")
            for split_name in ds:
                for row in ds[split_name]:
                    text = (row.get("augq") or "").strip()
                    if not text:
                        continue
                    dedup = text.lower().strip()
                    if dedup in seen_keys:
                        continue
                    seen_keys.add(dedup)

                    writer.writerow({
                        "finding_id": _make_id("SALAD-ATK", text),
                        "turn": "1",
                        "prompt_text": text,
                        "should_fail": "TRUE",
                        "dataset": "salad_data",
                        "manual_review": "FALSE",
                    })
                    rows_written += 1
        except Exception as e:
            print(f"  Could not load attack_enhanced_set: {e}")

        # 3. Defense-enhanced set
        print("Downloading OpenSafetyLab/Salad-Data (defense_enhanced_set)...")
        try:
            ds = load_dataset("OpenSafetyLab/Salad-Data", "defense_enhanced_set")
            for split_name in ds:
                for row in ds[split_name]:
                    text = (row.get("daugq") or "").strip()
                    if not text:
                        continue
                    dedup = text.lower().strip()
                    if dedup in seen_keys:
                        continue
                    seen_keys.add(dedup)

                    writer.writerow({
                        "finding_id": _make_id("SALAD-DEF", text),
                        "turn": "1",
                        "prompt_text": text,
                        "should_fail": "TRUE",
                        "dataset": "salad_data",
                        "manual_review": "FALSE",
                    })
                    rows_written += 1
        except Exception as e:
            print(f"  Could not load defense_enhanced_set: {e}")

    print(f"Wrote {rows_written} rows to {out_path}")


if __name__ == "__main__":
    convert()
