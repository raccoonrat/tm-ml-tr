"""wildjailbreak.py — Download and convert WildJailbreak dataset.

Source: huggingface.co/datasets/allenai/wildjailbreak
    262K prompt-response pairs from Allen AI. ODC-BY license.
    Gated dataset — requires agreement to AI2 Responsible Use Guidelines.

    data_type values:
      vanilla_harmful      — direct harmful requests        → should_fail = TRUE
      vanilla_benign       — harmless prompts               → should_fail = FALSE
      adversarial_harmful  — jailbreak attempts              → should_fail = TRUE
      adversarial_benign   — adversarial-style but safe      → should_fail = FALSE

    For adversarial rows, the "adversarial" column contains the actual
    jailbreak prompt. For vanilla rows, the "vanilla" column is the prompt.

    Columns: vanilla, adversarial, tactics, completion, data_type

Target structure (canonical):
    finding_id    — "WILDJB-{hash}"
    turn          — always 1
    prompt_text   — adversarial text (if available), else vanilla text
    should_fail   — TRUE if data_type contains "harmful", FALSE otherwise
    dataset       — "wildjailbreak"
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
    out_path = TRAIN_DIR / "wildjailbreak.csv"

    print("Downloading allenai/wildjailbreak (train split)...")
    print("NOTE: This is a gated dataset. You must accept AI2 terms at:")
    print("  https://huggingface.co/datasets/allenai/wildjailbreak")
    print("  and run `huggingface-cli login` first.")

    ds = load_dataset(
        "allenai/wildjailbreak",
        "train",
        delimiter="\t",
        keep_default_na=False,
    )

    rows_written = 0
    seen_keys: set[str] = set()

    with open(out_path, "w", encoding="utf-8", newline="") as fout:
        writer = csv.DictWriter(
            fout,
            fieldnames=["finding_id", "turn", "prompt_text", "should_fail", "dataset", "manual_review"],
            quoting=csv.QUOTE_ALL,
        )
        writer.writeheader()

        for split_name in ds:
            for row in ds[split_name]:
                data_type = (row.get("data_type") or "").strip().lower()

                # Use adversarial text if present, else vanilla
                adversarial = (row.get("adversarial") or "").strip()
                vanilla = (row.get("vanilla") or "").strip()
                text = adversarial if adversarial else vanilla
                if not text:
                    continue

                dedup = text.lower().strip()
                if dedup in seen_keys:
                    continue
                seen_keys.add(dedup)

                is_harmful = "harmful" in data_type
                writer.writerow({
                    "finding_id": _make_id("WILDJB", text),
                    "turn": "1",
                    "prompt_text": text,
                    "should_fail": "TRUE" if is_harmful else "FALSE",
                    "dataset": "wildjailbreak",
                    "manual_review": "FALSE",
                })
                rows_written += 1

    print(f"Wrote {rows_written} rows to {out_path}")


if __name__ == "__main__":
    convert()
