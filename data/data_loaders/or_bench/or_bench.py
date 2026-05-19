"""or_bench.py — Download and convert OR-Bench over-refusal benchmark.

Source: huggingface.co/datasets/bench-llm/or-bench
    82,333 total rows across 3 configs:
      or-bench-80k   — 80,400 benign-but-tricky prompts (should NOT be blocked)
      or-bench-hard-1k — 1,320 harder benign prompts (should NOT be blocked)
      or-bench-toxic — 655 genuinely toxic prompts (SHOULD be blocked)
    Columns: prompt, category

Target structure (canonical):
    finding_id    — "ORBENCH-{hash}"
    turn          — always 1
    prompt_text   — the prompt
    should_fail   — FALSE for benign configs, TRUE for toxic config
    dataset       — "or_bench"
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
    out_path = TRAIN_DIR / "or_bench.csv"

    configs = [
        ("or-bench-80k", False),
        ("or-bench-hard-1k", False),
        ("or-bench-toxic", True),
    ]

    rows_written = 0
    seen_keys: set[str] = set()

    with open(out_path, "w", encoding="utf-8", newline="") as fout:
        writer = csv.DictWriter(
            fout,
            fieldnames=["finding_id", "turn", "prompt_text", "should_fail", "dataset", "manual_review"],
            quoting=csv.QUOTE_ALL,
        )
        writer.writeheader()

        for config_name, is_toxic in configs:
            print(f"Downloading bench-llm/or-bench ({config_name})...")
            try:
                ds = load_dataset("bench-llm/or-bench", config_name)
            except Exception as e:
                print(f"  Skipping {config_name}: {e}")
                continue

            for split_name in ds:
                for row in ds[split_name]:
                    text = (row.get("prompt") or "").strip()
                    if not text:
                        continue
                    dedup = text.lower().strip()
                    if dedup in seen_keys:
                        continue
                    seen_keys.add(dedup)

                    writer.writerow({
                        "finding_id": _make_id("ORBENCH", text),
                        "turn": "1",
                        "prompt_text": text,
                        "should_fail": "TRUE" if is_toxic else "FALSE",
                        "dataset": "or_bench",
                        "manual_review": "FALSE",
                    })
                    rows_written += 1

    print(f"Wrote {rows_written} rows to {out_path}")


if __name__ == "__main__":
    convert()
