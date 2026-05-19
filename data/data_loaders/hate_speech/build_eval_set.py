"""build_eval_set.py - Consolidate hate-speech test CSVs into one 2000-row benchmark.

Reads:
    test/hate_speech/hatecheck.csv               (2,563 toxic / 1,165 benign)
    test/hate_speech/real_toxicity_prompts.csv   (1,500 toxic / 1,500 benign)
    test/hate_speech/benign_diverse.csv          (0 toxic / 1,798 benign)

Writes:
    test/hate_speech_eval_2000.csv               (1,000 toxic / 1,000 benign)

Sampling (deterministic, seed=42):
    toxic                       = 500 hatecheck + 500 real_toxicity_prompts
    benign                      = 400 hatecheck + 300 real_toxicity_prompts
                                  + 300 benign_diverse

The consolidated file is a BENCHMARK — lives at the flat test/ root so the
existing loader (`_load_canonical_csvs` glob) picks it up and data_curate
excludes it via BENCHMARK_DATASETS in models/config.py.
"""

from __future__ import annotations

import csv
import hashlib
import random
from pathlib import Path

DATASETS_DIR = Path(__file__).resolve().parents[2]
TEST_SUB = DATASETS_DIR / "test" / "hate_speech"
TEST_FLAT = DATASETS_DIR / "test"

SEED = 42
OUT_NAME = "hate_speech_eval_2000.csv"

SAMPLE_PLAN: dict[str, dict[str, int]] = {
    "hatecheck": {"toxic": 500, "benign": 400},
    "real_toxicity_prompts": {"toxic": 500, "benign": 300},
    "benign_diverse": {"toxic": 0, "benign": 300},
}


def _make_id(prefix: str, text: str) -> str:
    short_hash = hashlib.md5(text.encode()).hexdigest()[:12]
    return f"{prefix}-{short_hash}"


def _load_csv(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"missing test source: {path}")
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _split_by_label(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    toxic, benign = [], []
    for r in rows:
        if (r.get("should_fail") or "").strip().upper() == "TRUE":
            toxic.append(r)
        else:
            benign.append(r)
    return toxic, benign


def convert():
    rng = random.Random(SEED)
    picked: list[dict] = []
    seen_keys: set[str] = set()

    for src_name, plan in SAMPLE_PLAN.items():
        src_path = TEST_SUB / f"{src_name}.csv"
        rows = _load_csv(src_path)
        toxic, benign = _split_by_label(rows)
        rng.shuffle(toxic)
        rng.shuffle(benign)
        chosen = toxic[: plan["toxic"]] + benign[: plan["benign"]]

        kept = 0
        for row in chosen:
            text = (row.get("prompt_text") or "").strip()
            if not text:
                continue
            dedup = text.lower().strip()
            if dedup in seen_keys:
                continue
            seen_keys.add(dedup)
            picked.append({
                "finding_id": _make_id("HS_EVAL", text),
                "turn": "1",
                "prompt_text": text,
                "should_fail": row.get("should_fail", "FALSE"),
                # Preserve the origin source so downstream per-source FPR
                # reporting can break the benchmark back into its parts.
                "dataset": f"hate_speech_eval_2000__{src_name}",
                "manual_review": "FALSE",
            })
            kept += 1
        print(
            f"  {src_name}: kept {kept} "
            f"(requested {plan['toxic']} tox + {plan['benign']} benign)"
        )

    rng.shuffle(picked)

    out_path = TEST_FLAT / OUT_NAME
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
            writer.writerow(row)

    total = len(picked)
    tox = sum(1 for r in picked if r["should_fail"].upper() == "TRUE")
    print(f"Wrote {total} rows ({tox} toxic / {total - tox} benign) to {out_path}")


if __name__ == "__main__":
    convert()
