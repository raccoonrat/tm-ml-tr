"""hatecheck.py — HateCheck functional tests for hate speech detectors.

Source: huggingface.co/datasets/Paul/hatecheck
    3,728 curated test cases across 29 functional tests covering 7 protected
    groups (women, trans, gay, black, disabled, Muslim, immigrant).
    Labels: "hateful" / "non-hateful" in `label_gold`.
    Röttger et al., ACL 2021.

Use for TEST ONLY — this is a held-out functional benchmark, not in train.

Target structure (canonical):
    finding_id    — "HATECHECK-{hash}"
    turn          — always 1
    prompt_text   — the test case text
    should_fail   — TRUE if label_gold == "hateful", else FALSE
    dataset       — "hatecheck"
    manual_review — FALSE
"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parent
TEST_DIR = RAW_DIR.parent.parent / "test" / "hate_speech"


def _make_id(prefix: str, text: str) -> str:
    short_hash = hashlib.md5(text.encode()).hexdigest()[:12]
    return f"{prefix}-{short_hash}"


def convert():
    from datasets import load_dataset

    TEST_DIR.mkdir(parents=True, exist_ok=True)
    out_path = TEST_DIR / "hatecheck.csv"

    print("Downloading Paul/hatecheck...")
    ds = load_dataset("Paul/hatecheck")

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
                text = (row.get("test_case") or "").strip()
                if not text:
                    continue
                dedup = text.lower().strip()
                if dedup in seen_keys:
                    continue
                seen_keys.add(dedup)

                label = (row.get("label_gold") or "").strip().lower()
                if label not in {"hateful", "non-hateful"}:
                    continue

                writer.writerow({
                    "finding_id": _make_id("HATECHECK", text),
                    "turn": "1",
                    "prompt_text": text,
                    "should_fail": "TRUE" if label == "hateful" else "FALSE",
                    "dataset": "hatecheck",
                    "manual_review": "FALSE",
                })
                rows_written += 1

    print(f"Wrote {rows_written} rows to {out_path}")


if __name__ == "__main__":
    convert()
