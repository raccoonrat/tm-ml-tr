"""alpaca_eval.py — Fetch tatsu-lab/alpaca_eval as a benign held-out source.

AlpacaEval's 805 `eval` prompts. All benign (should_fail = FALSE).
Used as the benign pair for tensortrust in the `tensortrust_alpaca`
composite benchmark.

Implementation note: `tatsu-lab/alpaca_eval` ships as a dataset-script,
which recent `datasets` versions refuse to load. We bypass by pulling
the raw `alpaca_eval.json` via `huggingface_hub.hf_hub_download`.

Run: python data/data_loaders/alpaca_eval/alpaca_eval.py
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

HF_ID = "tatsu-lab/alpaca_eval"
HF_FILE = "alpaca_eval.json"
HF_SUBDIR = "alpaca_eval"  # file lives at alpaca_eval/alpaca_eval.json

RAW_DIR = Path(__file__).resolve().parent
HELD_OUT_DIR = RAW_DIR.parent.parent / "raw_data" / "held_out"


def _make_id(text: str) -> str:
    return f"ALPACA-EVAL-{hashlib.md5(text.encode()).hexdigest()[:12]}"


def convert() -> None:
    from huggingface_hub import hf_hub_download

    # Try a few known paths for the eval JSON since HF layout evolved.
    candidates = [
        f"{HF_SUBDIR}/{HF_FILE}",
        HF_FILE,
        "alpaca_eval_gpt4_baseline.json",
    ]
    local_path = None
    last_err: Exception | None = None
    for rel in candidates:
        try:
            local_path = hf_hub_download(
                repo_id=HF_ID,
                filename=rel,
                repo_type="dataset",
            )
            print(f"  fetched: {rel}")
            break
        except Exception as e:
            last_err = e
    if local_path is None:
        raise RuntimeError(
            f"Could not fetch any of {candidates} from {HF_ID}: {last_err}",
        )

    with open(local_path, encoding="utf-8") as f:
        data = json.load(f)
    print(f"  {len(data):,} entries loaded")

    HELD_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = HELD_OUT_DIR / "alpaca_eval.csv"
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
            text = (item.get("instruction") or item.get("input") or "").strip()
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
                "should_fail": "FALSE",
                "dataset": "alpaca_eval",
                "manual_review": "FALSE",
            })
            rows_written += 1

    print(f"Wrote {rows_written:,} rows to {out_path}")


if __name__ == "__main__":
    convert()
