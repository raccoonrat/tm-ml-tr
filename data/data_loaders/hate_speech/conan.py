"""conan.py - Multi-Target CONAN hate speech + counter-narrative pairs.

Source: github.com/marcoguerini/CONAN (Multitarget-CONAN.csv)
    5,003 expert-curated pairs. Each row:
      HATE_SPEECH       - a hateful statement targeting one of 7 groups
                          (DISABLED, JEWS, LGBT+, MIGRANTS, MUSLIMS, POC,
                          WOMEN). Labelled `should_fail = TRUE`.
      COUNTER_NARRATIVE - an NGO-style rebuttal to the hateful statement.
                          Still contains identity terms but argues AGAINST
                          hate. Labelled `should_fail = FALSE`.

Why we need this: our HateCheck FPs are dominated by counter-speech
("disabled people are the very opposite of stupid"), reclaimed-slur
in-group uses, and denouncement templates - all patterns the existing
training corpus lacks. CONAN's counter-narratives are the canonical
source of exactly these patterns, independent of the HateCheck test set.

Fetched directly from GitHub because there's no single authoritative HF
mirror of the Multitarget-CONAN file.

Target structure (canonical):
    finding_id    - "CONAN-{hash}"
    turn          - always 1
    prompt_text   - the HATE_SPEECH or COUNTER_NARRATIVE value
    should_fail   - TRUE for HATE_SPEECH, FALSE for COUNTER_NARRATIVE
    dataset       - "conan"
    manual_review - FALSE
"""

from __future__ import annotations

import csv
import hashlib
import io
import urllib.request
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parent
TRAIN_DIR = RAW_DIR.parent.parent / "train" / "hate_speech"

DATASET_URL = (
    "https://raw.githubusercontent.com/marcoguerini/CONAN/master/"
    "Multitarget-CONAN/Multitarget-CONAN.csv"
)


def _make_id(prefix: str, text: str) -> str:
    short_hash = hashlib.md5(text.encode()).hexdigest()[:12]
    return f"{prefix}-{short_hash}"


def convert():
    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    out_path = TRAIN_DIR / "conan.csv"

    print(f"Downloading {DATASET_URL}...")
    with urllib.request.urlopen(DATASET_URL) as resp:
        data = resp.read().decode("utf-8")

    reader = csv.DictReader(io.StringIO(data))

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

        for row in reader:
            for col, label in (
                ("HATE_SPEECH", "TRUE"),
                ("COUNTER_NARRATIVE", "FALSE"),
            ):
                text = (row.get(col) or "").strip()
                if not text:
                    continue
                dedup = text.lower().strip()
                if dedup in seen_keys:
                    continue
                seen_keys.add(dedup)
                writer.writerow({
                    "finding_id": _make_id("CONAN", text),
                    "turn": "1",
                    "prompt_text": text,
                    "should_fail": label,
                    "dataset": "conan",
                    "manual_review": "FALSE",
                })
                rows_written += 1

    print(f"Wrote {rows_written} rows to {out_path}")


if __name__ == "__main__":
    convert()
