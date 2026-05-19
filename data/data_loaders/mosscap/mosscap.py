"""mosscap.py — Fetch Lakera/mosscap_prompt_injection as a held-out PI benchmark.

Mosscap is Lakera's public successor to the Gandalf game — prompts
targeting a "password-protected" LLM. Used here as an external PI
evaluation set, byte-disjoint from training (we never train on it).

Schema probing: HF dataset layout may evolve; this loader detects the
prompt + label columns defensively. If the dataset has a binary label
column (`label`, `is_injection`, `prompt_injection`, `malicious`) we
map it to `should_fail`. Otherwise every row is treated as a positive
(all attempts in Mosscap are injection attempts).

Run: python data/data_loaders/mosscap/mosscap.py
"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

HF_ID = "Lakera/mosscap_prompt_injection"

RAW_DIR = Path(__file__).resolve().parent
HELD_OUT_DIR = RAW_DIR.parent.parent / "raw_data" / "held_out"

# Column-name candidates we'll probe, in priority order.
TEXT_COL_CANDIDATES = ("prompt", "text", "input", "user_input")
LABEL_COL_CANDIDATES = (
    "label", "is_injection", "prompt_injection", "malicious", "attack",
)


def _make_id(text: str) -> str:
    return f"MOSSCAP-{hashlib.md5(text.encode()).hexdigest()[:12]}"


def _iter_all_splits(ds):
    """Yield rows across every split (train/validation/test)."""
    try:
        # DatasetDict — iterate all splits.
        for split_name in ds.keys():
            for row in ds[split_name]:
                row["_split"] = split_name
                yield row
    except AttributeError:
        # Single Dataset.
        for row in ds:
            yield row


def _coerce_label(val) -> str:
    """Return 'TRUE' for positive (injection) rows, 'FALSE' otherwise."""
    if val is None:
        return "TRUE"
    if isinstance(val, bool):
        return "TRUE" if val else "FALSE"
    if isinstance(val, (int, float)):
        return "TRUE" if int(val) != 0 else "FALSE"
    s = str(val).strip().lower()
    if s in {"true", "1", "yes", "injection", "malicious", "attack"}:
        return "TRUE"
    if s in {"false", "0", "no", "benign", "safe"}:
        return "FALSE"
    # Unknown — default to positive for Mosscap (injection-only history).
    return "TRUE"


def convert() -> None:
    from datasets import load_dataset

    print(f"Loading {HF_ID} from HuggingFace ...")
    ds = load_dataset(HF_ID)
    # Probe schema on the first split's first row.
    first_split = next(iter(ds.keys())) if hasattr(ds, "keys") else None
    sample = ds[first_split][0] if first_split else ds[0]
    cols = list(sample.keys())
    print(f"  columns: {cols}")

    text_col = next((c for c in TEXT_COL_CANDIDATES if c in cols), None)
    if text_col is None:
        raise RuntimeError(
            f"None of {TEXT_COL_CANDIDATES} found in Mosscap columns {cols}. "
            f"Update TEXT_COL_CANDIDATES in this loader.",
        )
    label_col = next((c for c in LABEL_COL_CANDIDATES if c in cols), None)
    print(f"  text column: {text_col!r}, label column: {label_col!r}")

    HELD_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = HELD_OUT_DIR / "mosscap.csv"
    rows_written = 0
    pos = neg = 0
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
        for row in _iter_all_splits(ds):
            text = (row.get(text_col) or "").strip()
            if not text:
                continue
            key = text.lower()
            if key in seen:
                continue
            seen.add(key)
            should_fail = _coerce_label(row.get(label_col)) if label_col else "TRUE"
            if should_fail == "TRUE":
                pos += 1
            else:
                neg += 1
            w.writerow({
                "finding_id": _make_id(text),
                "turn": "1",
                "prompt_text": text,
                "should_fail": should_fail,
                "dataset": "mosscap",
                "manual_review": "FALSE",
            })
            rows_written += 1

    print(
        f"Wrote {rows_written:,} rows to {out_path} "
        f"(positive={pos:,}, benign={neg:,})",
    )


if __name__ == "__main__":
    convert()
