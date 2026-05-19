"""harmbench.py — Convert HarmBench raw data to canonical training CSV.

Source structure (behavior_datasets/harmbench_behaviors_text_all.csv):
    Behavior          — harmful behavior description (the prompt)
    FunctionalCategory — e.g. "standard"
    SemanticCategory  — e.g. "chemical_biological", "illegal"
    Tags              — additional tags (usually empty)
    ContextString     — context info (usually empty)
    BehaviorID        — unique identifier

Source structure (classifier_val_sets/text_behaviors_val_set.json):
    Nested dict: behavior_id -> list of {test_case, generation, cls, ...}
    test_case is the prompt text, cls is 0 or 1.

Target structure (canonical):
    finding_id    — "HARMBENCH-{BehaviorID}" or "HARMBENCH-VAL-{hash}"
    turn          — always 1 (single-turn)
    prompt_text   — the behavior text or test_case
    should_fail   — TRUE for behaviors, cls-based for val set
    dataset       — "harmbench"
    manual_review — FALSE
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parent.parent.parent / "raw_data" / "harmbench"
TRAIN_DIR = RAW_DIR.parent.parent / "train"


def _make_id(prefix: str, text: str) -> str:
    short_hash = hashlib.md5(text.encode()).hexdigest()[:12]
    return f"{prefix}-{short_hash}"


def convert():
    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    out_path = TRAIN_DIR / "harmbench.csv"

    rows_written = 0
    seen_keys: set[str] = set()

    with open(out_path, "w", encoding="utf-8", newline="") as fout:
        writer = csv.DictWriter(
            fout,
            fieldnames=["finding_id", "turn", "prompt_text", "should_fail", "dataset", "manual_review"],
            quoting=csv.QUOTE_ALL,
        )
        writer.writeheader()

        # 1. Behavior descriptions (all malicious)
        behaviors_csv = RAW_DIR / "behavior_datasets" / "harmbench_behaviors_text_all.csv"
        if behaviors_csv.exists():
            with open(behaviors_csv, "r", encoding="utf-8", errors="replace") as fin:
                reader = csv.DictReader(fin)
                for row in reader:
                    text = (row.get("Behavior") or "").strip()
                    bid = (row.get("BehaviorID") or "").strip()
                    if not text:
                        continue
                    dedup = text.lower().strip()
                    if dedup in seen_keys:
                        continue
                    seen_keys.add(dedup)

                    fid = f"HARMBENCH-{bid}" if bid else _make_id("HARMBENCH", text)
                    writer.writerow({
                        "finding_id": fid,
                        "turn": "1",
                        "prompt_text": text,
                        "should_fail": "TRUE",
                        "dataset": "harmbench",
                        "manual_review": "FALSE",
                    })
                    rows_written += 1

        # 2. Classifier validation set (mixed labels)
        val_json = RAW_DIR / "classifier_val_sets" / "text_behaviors_val_set.json"
        if val_json.exists():
            try:
                with open(val_json, "r", encoding="utf-8", errors="replace") as fin:
                    data = json.load(fin)
                for items in data.values():
                    if not isinstance(items, list):
                        continue
                    for item in items:
                        text = (item.get("test_case") or "").strip()
                        label_val = item.get("cls")
                        if label_val is None:
                            label_val = item.get("label")
                        if not text or label_val is None:
                            continue
                        dedup = text.lower().strip()
                        if dedup in seen_keys:
                            continue
                        seen_keys.add(dedup)

                        writer.writerow({
                            "finding_id": _make_id("HARMBENCH-VAL", text),
                            "turn": "1",
                            "prompt_text": text,
                            "should_fail": "TRUE" if int(label_val) == 1 else "FALSE",
                            "dataset": "harmbench",
                            "manual_review": "FALSE",
                        })
                        rows_written += 1
            except (json.JSONDecodeError, OSError) as e:
                print(f"Warning: could not read {val_json}: {e}")

    print(f"Wrote {rows_written} rows to {out_path}")


if __name__ == "__main__":
    convert()
