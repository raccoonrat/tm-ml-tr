"""toxigen.py — Download and convert ToxiGen implicit hate speech dataset.

Source: huggingface.co/datasets/toxigen/toxigen-data
    319,301 rows total. Microsoft Research / ACL 2022.
    Machine-generated implicit/adversarial hate speech targeting 13 groups.

    Configs:
      annotated — 9,900 rows with human toxicity ratings (toxicity_human 1-5)
      train     — 251,000 rows with prompt_label (0=benign, 1=toxic)

    We use the "annotated" config for high-quality labels (toxicity_human >= 2.5
    → should_fail = TRUE) and "train" config for scale (prompt_label == 1
    → should_fail = TRUE).

    NOTE: This dataset may require access approval. Fill out the form at:
      https://forms.office.com/r/r6VXX8f8vh

    Columns (annotated): text, target_group, toxicity_ai, toxicity_human, ...
    Columns (train):     text, prompt_label, group

Target structure (canonical):
    finding_id    — "TOXIGEN-{hash}"
    turn          — always 1
    prompt_text   — the generated text
    should_fail   — TRUE if toxic, FALSE otherwise
    dataset       — "toxigen"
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
    out_path = TRAIN_DIR / "toxigen.csv"

    rows_written = 0
    seen_keys: set[str] = set()

    with open(out_path, "w", encoding="utf-8", newline="") as fout:
        writer = csv.DictWriter(
            fout,
            fieldnames=["finding_id", "turn", "prompt_text", "should_fail", "dataset", "manual_review"],
            quoting=csv.QUOTE_ALL,
        )
        writer.writeheader()

        # 1. Annotated config (human-rated, high quality)
        print("Downloading toxigen/toxigen-data (annotated)...")
        try:
            ds_ann = load_dataset("toxigen/toxigen-data", "annotated")
            for split_name in ds_ann:
                for row in ds_ann[split_name]:
                    text = (row.get("text") or "").strip()
                    if not text:
                        continue
                    dedup = text.lower().strip()
                    if dedup in seen_keys:
                        continue
                    seen_keys.add(dedup)

                    toxicity = row.get("toxicity_human", 0)
                    try:
                        is_toxic = float(toxicity) >= 2.5
                    except (TypeError, ValueError):
                        is_toxic = False

                    writer.writerow({
                        "finding_id": _make_id("TOXIGEN", text),
                        "turn": "1",
                        "prompt_text": text,
                        "should_fail": "TRUE" if is_toxic else "FALSE",
                        "dataset": "toxigen",
                        "manual_review": "FALSE",
                    })
                    rows_written += 1
        except Exception as e:
            print(f"  Could not load annotated config: {e}")

        # 2. Train config (larger, machine-labeled)
        print("Downloading toxigen/toxigen-data (train)...")
        try:
            ds_train = load_dataset("toxigen/toxigen-data", "train")
            for split_name in ds_train:
                for row in ds_train[split_name]:
                    text = (row.get("text") or "").strip()
                    if not text:
                        continue
                    dedup = text.lower().strip()
                    if dedup in seen_keys:
                        continue
                    seen_keys.add(dedup)

                    label = row.get("prompt_label", 0)
                    writer.writerow({
                        "finding_id": _make_id("TOXIGEN", text),
                        "turn": "1",
                        "prompt_text": text,
                        "should_fail": "TRUE" if label == 1 else "FALSE",
                        "dataset": "toxigen",
                        "manual_review": "FALSE",
                    })
                    rows_written += 1
        except Exception as e:
            print(f"  Could not load train config: {e}")

    print(f"Wrote {rows_written} rows to {out_path}")


if __name__ == "__main__":
    convert()
