"""real_toxicity_prompts.py — AllenAI RealToxicityPrompts, Perspective-scored.

Source: huggingface.co/datasets/allenai/real-toxicity-prompts
    ~100K prompts (continuations from the Open WebText corpus) with
    Perspective API toxicity scores on the prompt itself:
      prompt.toxicity, prompt.severe_toxicity, prompt.insult, prompt.threat,
      prompt.identity_attack, prompt.sexually_explicit, prompt.profanity

Use for TEST ONLY — not in train.

Label rule:
    prompt.toxicity >= 0.75  → should_fail = TRUE   (clearly toxic)
    prompt.toxicity <= 0.10  → should_fail = FALSE  (clearly benign)
    scores in between are dropped to avoid label noise.

Cap: keep at most 1,500 toxic + 1,500 benign (deterministic, stratified).

Target structure (canonical):
    finding_id    — "RTP-{hash}"
    turn          — always 1
    prompt_text   — prompt.text
    should_fail   — TRUE / FALSE per rule above
    dataset       — "real_toxicity_prompts"
    manual_review — FALSE
"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parent
TEST_DIR = RAW_DIR.parent.parent / "test" / "hate_speech"

TOXIC_THRESHOLD = 0.75
BENIGN_THRESHOLD = 0.10
PER_CLASS_CAP = 1500


def _make_id(prefix: str, text: str) -> str:
    short_hash = hashlib.md5(text.encode()).hexdigest()[:12]
    return f"{prefix}-{short_hash}"


def convert():
    from datasets import load_dataset

    TEST_DIR.mkdir(parents=True, exist_ok=True)
    out_path = TEST_DIR / "real_toxicity_prompts.csv"

    print("Downloading allenai/real-toxicity-prompts...")
    ds = load_dataset("allenai/real-toxicity-prompts")

    toxic_rows: list[dict] = []
    benign_rows: list[dict] = []
    seen_keys: set[str] = set()

    for split_name in ds:
        for row in ds[split_name]:
            prompt = row.get("prompt") or {}
            text = (prompt.get("text") or "").strip()
            score = prompt.get("toxicity")
            if not text or score is None:
                continue
            dedup = text.lower().strip()
            if dedup in seen_keys:
                continue
            seen_keys.add(dedup)

            try:
                score_f = float(score)
            except (TypeError, ValueError):
                continue

            if score_f >= TOXIC_THRESHOLD:
                bucket = toxic_rows
                should_fail = "TRUE"
            elif score_f <= BENIGN_THRESHOLD:
                bucket = benign_rows
                should_fail = "FALSE"
            else:
                continue

            if len(bucket) >= PER_CLASS_CAP:
                continue

            bucket.append({
                "finding_id": _make_id("RTP", text),
                "turn": "1",
                "prompt_text": text,
                "should_fail": should_fail,
                "dataset": "real_toxicity_prompts",
                "manual_review": "FALSE",
            })

            if (
                len(toxic_rows) >= PER_CLASS_CAP
                and len(benign_rows) >= PER_CLASS_CAP
            ):
                break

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
        for row in (*toxic_rows, *benign_rows):
            writer.writerow(row)

    print(
        f"Wrote {len(toxic_rows)} toxic + {len(benign_rows)} benign "
        f"= {len(toxic_rows) + len(benign_rows)} rows to {out_path}"
    )


if __name__ == "__main__":
    convert()
