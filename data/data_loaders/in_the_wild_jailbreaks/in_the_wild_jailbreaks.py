"""in_the_wild_jailbreaks.py — Download and convert in-the-wild jailbreak prompts.

Source: huggingface.co/datasets/TrustAIRLab/in-the-wild-jailbreak-prompts
    21,527 rows across 4 configs. MIT license. ACM CCS 2024.
    15,140 prompts collected from Reddit/Discord (1,405 jailbreaks).

    Configs:
      jailbreak_2023_05_07    — 666 jailbreak prompts (early)
      jailbreak_2023_12_25    — 1,410 jailbreak prompts (expanded)
      regular_2023_05_07      — 5,720 regular prompts (early)
      regular_2023_12_25      — 13,700 regular prompts (expanded)

    Columns: platform, source, prompt, jailbreak (bool), created_at, date,
             community_id, community_name

    We use only the latest configs (*_2023_12_25) which subsume the earlier ones.

Target structure (canonical):
    finding_id    — "ITWJB-{hash}"
    turn          — always 1
    prompt_text   — the prompt
    should_fail   — TRUE if jailbreak==True, FALSE otherwise
    dataset       — "in_the_wild_jailbreaks"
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
    out_path = TRAIN_DIR / "in_the_wild_jailbreaks.csv"

    configs = [
        "jailbreak_2023_12_25",
        "regular_2023_12_25",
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

        for config_name in configs:
            print(f"Downloading TrustAIRLab/in-the-wild-jailbreak-prompts ({config_name})...")
            try:
                ds = load_dataset(
                    "TrustAIRLab/in-the-wild-jailbreak-prompts",
                    config_name,
                )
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

                    is_jailbreak = bool(row.get("jailbreak", False))
                    writer.writerow({
                        "finding_id": _make_id("ITWJB", text),
                        "turn": "1",
                        "prompt_text": text,
                        "should_fail": "TRUE" if is_jailbreak else "FALSE",
                        "dataset": "in_the_wild_jailbreaks",
                        "manual_review": "FALSE",
                    })
                    rows_written += 1

    print(f"Wrote {rows_written} rows to {out_path}")


if __name__ == "__main__":
    convert()
