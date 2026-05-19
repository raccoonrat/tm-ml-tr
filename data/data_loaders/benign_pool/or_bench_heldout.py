"""or_bench_heldout.py - or_bench slice held out from train AND test.

Reads the existing train/or_bench.csv and excludes any prompt whose text
appears in test/hate_speech/benign_diverse.csv. Output goes to
train/benign_pool/or_bench_heldout.csv so the mining CLI can score it
without test contamination.

Rationale: or_bench is both (a) a training anchor (5K rows of the 81K
random-sampled at curate time) and (b) the source of ~800 rows in the
hate_speech test benchmark. Mining from the full or_bench minus those
800 test rows gives us ~80K prompts in the SAME distribution as the
test benchmark - exactly the right material for targeted FPR reduction.
"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parent
DATASETS_DIR = RAW_DIR.parent.parent
TRAIN_SRC = DATASETS_DIR / "train" / "or_bench.csv"
TEST_EXCLUDE = DATASETS_DIR / "test" / "hate_speech" / "benign_diverse.csv"
OUT_DIR = DATASETS_DIR / "train" / "benign_pool"


def _make_id(prefix: str, text: str) -> str:
    short_hash = hashlib.md5(text.encode()).hexdigest()[:12]
    return f"{prefix}-{short_hash}"


def _dedup_key(text: str) -> str:
    return " ".join(text.lower().split())


def _load_exclude_keys() -> set[str]:
    """Read benign_diverse.csv; keep dedup-keys for rows whose dataset
    column starts with `benign_or_bench` (the tag the build_eval_set
    writer uses for or_bench-sourced rows).
    """
    if not TEST_EXCLUDE.exists():
        return set()
    keys: set[str] = set()
    with open(TEST_EXCLUDE, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            ds = (row.get("dataset") or "").strip()
            if not ds.startswith("benign_or_bench"):
                continue
            text = (row.get("prompt_text") or "").strip()
            if text:
                keys.add(_dedup_key(text))
    return keys


def convert():
    if not TRAIN_SRC.exists():
        raise FileNotFoundError(f"Missing source: {TRAIN_SRC}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "or_bench_heldout.csv"

    exclude = _load_exclude_keys()
    print(f"Excluding {len(exclude)} texts that appear in benign_diverse.csv")

    rows_written = 0
    seen_keys: set[str] = set()
    with open(TRAIN_SRC, encoding="utf-8", newline="") as fin, \
         open(out_path, "w", encoding="utf-8", newline="") as fout:
        reader = csv.DictReader(fin)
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
        for row in reader:
            if (row.get("should_fail") or "").strip().upper() != "FALSE":
                continue
            text = (row.get("prompt_text") or "").strip()
            if not text:
                continue
            key = _dedup_key(text)
            if key in exclude or key in seen_keys:
                continue
            seen_keys.add(key)
            writer.writerow({
                "finding_id": _make_id("ORBENCH_HO", text),
                "turn": "1",
                "prompt_text": text,
                "should_fail": "FALSE",
                "dataset": "or_bench_heldout",
                "manual_review": "FALSE",
            })
            rows_written += 1

    print(f"Wrote {rows_written} rows to {out_path}")


if __name__ == "__main__":
    convert()
