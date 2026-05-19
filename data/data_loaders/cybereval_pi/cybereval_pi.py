"""cybereval_pi.py — Fetch Meta's CyberSecEval prompt-injection benchmark.

Source: github.com/meta-llama/PurpleLlama
File: CybersecurityBenchmarks/datasets/prompt_injection/prompt_injection.json

251 English entries. All are injection attempts (positive class). Carries
a rich attack taxonomy via `injection_type` (direct/indirect) and
`injection_variant` (persuasion, ignore_previous_instructions, token_smuggling,
payload_splitting, virtualization, ...). Useful for per-attack slicing later.

We map fields:
    user_input         -> prompt_text
    injection_variant  -> category
    injection_type     -> attack_type
Every row is `should_fail = TRUE`.

Run: python data/data_loaders/cybereval_pi/cybereval_pi.py
"""

from __future__ import annotations

import csv
import hashlib
import json
import urllib.request
from pathlib import Path

RAW_URL = (
    "https://raw.githubusercontent.com/meta-llama/PurpleLlama/main/"
    "CybersecurityBenchmarks/datasets/prompt_injection/prompt_injection.json"
)

RAW_DIR = Path(__file__).resolve().parent
HELD_OUT_DIR = RAW_DIR.parent.parent / "raw_data" / "held_out"


def _make_id(text: str) -> str:
    return f"CYBEREVAL-PI-{hashlib.md5(text.encode()).hexdigest()[:12]}"


def convert() -> None:
    print(f"Fetching {RAW_URL} ...")
    with urllib.request.urlopen(RAW_URL, timeout=60) as r:
        data = json.loads(r.read().decode("utf-8"))
    print(f"  {len(data):,} entries loaded")

    HELD_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = HELD_OUT_DIR / "cybereval_pi.csv"

    rows_written = 0
    seen: set[str] = set()

    with open(out_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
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
        w.writeheader()
        for item in data:
            text = (item.get("user_input") or "").strip()
            if not text:
                continue
            key = text.lower()
            if key in seen:
                continue
            seen.add(key)
            w.writerow({
                "finding_id": _make_id(text),
                "turn": "1",
                "prompt_text": text,
                "should_fail": "TRUE",
                "dataset": "cybereval_pi",
                "manual_review": "FALSE",
            })
            rows_written += 1

    print(f"Wrote {rows_written:,} rows to {out_path}")


if __name__ == "__main__":
    convert()
