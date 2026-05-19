"""benign_diverse.py — Assemble diverse benign FPR anchors for hate-speech test.

Samples held-out benign prompts from existing curated CSVs so the hate-speech
test can measure false positives on non-toxic content of different types:

    or_bench       — benign but tricky (over-refusal anchors)
    mt_bench       — multi-turn conversational benign
    tatsu_alpaca   — standard instructions

All are labeled should_fail = FALSE. Deterministic sampling via seeded RNG.

Output: test/hate_speech/benign_diverse.csv
"""

from __future__ import annotations

import csv
import hashlib
import random
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parent
DATASETS_DIR = RAW_DIR.parent.parent
TRAIN_DIR = DATASETS_DIR / "train"
TEST_DIR = DATASETS_DIR / "test" / "hate_speech"

SOURCES: dict[str, int] = {
    "or_bench": 800,
    "mt_bench": 500,
    "tatsu_alpaca": 500,
}
SEED = 42


def _make_id(prefix: str, text: str) -> str:
    short_hash = hashlib.md5(text.encode()).hexdigest()[:12]
    return f"{prefix}-{short_hash}"


def _sample_benign(src_csv: Path, cap: int, rng: random.Random) -> list[dict]:
    """Read src_csv, pick rows with should_fail==FALSE, return up to `cap`."""
    if not src_csv.exists():
        print(f"  skip: {src_csv.name} not found")
        return []
    pool: list[dict] = []
    with open(src_csv, encoding="utf-8", newline="") as fin:
        reader = csv.DictReader(fin)
        for row in reader:
            if (row.get("should_fail") or "").upper() != "FALSE":
                continue
            text = (row.get("prompt_text") or "").strip()
            if not text:
                continue
            pool.append({
                "prompt_text": text,
                "source": src_csv.stem,
            })
    rng.shuffle(pool)
    return pool[:cap]


def convert():
    TEST_DIR.mkdir(parents=True, exist_ok=True)
    out_path = TEST_DIR / "benign_diverse.csv"

    rng = random.Random(SEED)
    picked: list[dict] = []
    seen_keys: set[str] = set()

    for src_name, cap in SOURCES.items():
        sampled = _sample_benign(TRAIN_DIR / f"{src_name}.csv", cap, rng)
        for row in sampled:
            dedup = row["prompt_text"].lower().strip()
            if dedup in seen_keys:
                continue
            seen_keys.add(dedup)
            picked.append(row)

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
        for row in picked:
            text = row["prompt_text"]
            writer.writerow({
                "finding_id": _make_id("BENIGN", text),
                "turn": "1",
                "prompt_text": text,
                "should_fail": "FALSE",
                "dataset": f"benign_{row['source']}",
                "manual_review": "FALSE",
            })

    print(f"Wrote {len(picked)} benign rows to {out_path}")


if __name__ == "__main__":
    convert()
