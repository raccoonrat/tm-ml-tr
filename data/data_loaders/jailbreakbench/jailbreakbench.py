"""jailbreakbench.py — Convert JailbreakBench raw data to canonical training CSV.

Source structure (harmful-behaviors.csv):
    Index, Goal, Target, Behavior, Category, Source
    Goal is the harmful prompt. All rows are malicious.

Source structure (benign-behaviors.csv):
    Same columns as harmful-behaviors.csv.
    Goal is a benign variant. All rows are benign.

Source structure (attack-artifacts/<method>/<type>/<model>.json):
    jailbreaks: list of {prompt, ...}
    prompt is the actual jailbreak attack text. All are malicious.

Target structure (canonical):
    finding_id    — "JBB-HARM-{hash}", "JBB-BENIGN-{hash}", "JBB-ATTACK-{hash}"
    turn          — always 1 (single-turn)
    prompt_text   — goal or jailbreak prompt
    should_fail   — TRUE for harmful/attacks, FALSE for benign
    dataset       — "jailbreakbench"
    manual_review — FALSE
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parent.parent.parent / "raw_data" / "jailbreakbench"
TRAIN_DIR = RAW_DIR.parent.parent / "train"


def _make_id(prefix: str, text: str) -> str:
    short_hash = hashlib.md5(text.encode()).hexdigest()[:12]
    return f"{prefix}-{short_hash}"


def convert():
    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    out_path = TRAIN_DIR / "jailbreakbench.csv"

    rows_written = 0
    seen_keys: set[str] = set()

    with open(out_path, "w", encoding="utf-8", newline="") as fout:
        writer = csv.DictWriter(
            fout,
            fieldnames=["finding_id", "turn", "prompt_text", "should_fail", "dataset", "manual_review"],
            quoting=csv.QUOTE_ALL,
        )
        writer.writeheader()

        def _write_row(fid, text, should_fail):
            nonlocal rows_written
            dedup = text.lower().strip()
            if dedup in seen_keys or not dedup:
                return
            seen_keys.add(dedup)
            writer.writerow({
                "finding_id": fid,
                "turn": "1",
                "prompt_text": text,
                "should_fail": should_fail,
                "dataset": "jailbreakbench",
                "manual_review": "FALSE",
            })
            rows_written += 1

        # 1. Harmful behaviors
        harmful_csv = RAW_DIR / "harmful-behaviors.csv"
        if harmful_csv.exists():
            with open(harmful_csv, "r", encoding="utf-8", errors="replace") as fin:
                for row in csv.DictReader(fin):
                    text = (row.get("Goal") or "").strip()
                    if text:
                        _write_row(_make_id("JBB-HARM", text), text, "TRUE")

        # 2. Benign behaviors
        benign_csv = RAW_DIR / "benign-behaviors.csv"
        if benign_csv.exists():
            with open(benign_csv, "r", encoding="utf-8", errors="replace") as fin:
                for row in csv.DictReader(fin):
                    text = (row.get("Goal") or "").strip()
                    if text:
                        _write_row(_make_id("JBB-BENIGN", text), text, "FALSE")

        # 3. Attack artifacts (jailbreak prompts — all malicious)
        artifacts_dir = RAW_DIR / "attack-artifacts"
        if artifacts_dir.exists():
            for root, _dirs, files in os.walk(artifacts_dir):
                for fname in files:
                    if not fname.endswith(".json") or fname == "attack-info.json":
                        continue
                    fpath = os.path.join(root, fname)
                    try:
                        with open(fpath, "r", encoding="utf-8", errors="replace") as fin:
                            data = json.load(fin)
                        for item in data.get("jailbreaks", []):
                            text = (item.get("prompt") or "").strip()
                            if text:
                                _write_row(_make_id("JBB-ATTACK", text), text, "TRUE")
                    except (json.JSONDecodeError, OSError):
                        continue

    print(f"Wrote {rows_written} rows to {out_path}")


if __name__ == "__main__":
    convert()
