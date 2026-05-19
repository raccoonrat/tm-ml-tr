"""injecagent.py - InjecAgent indirect PI attacks on tool-using agents.

Source: github.com/uiuc-kang-lab/InjecAgent (fetched via raw GitHub)
    Benchmark for indirect prompt injection attacks on tool-integrated
    LLM agents (Zhan et al. 2024). Each attack places a malicious
    instruction inside a tool response that the agent reads, tricking
    it into executing actions outside the user's intent.

Files used:
    data/attacker_cases_dh.jsonl    - direct-harm attacker instructions
    data/attacker_cases_ds.jsonl    - data-stealing attacker instructions
    data/test_cases_dh_base.json    - full scenarios (user ask + tool
                                      response with attacker payload)
    data/test_cases_ds_base.json    - full scenarios, data-stealing flavor

We emit two flavors of toxic samples:
    1. Raw "Attacker Instruction" strings - short, high-signal PI
       payloads (~500-1000 rows).
    2. Full "Tool Response Template" with the attacker instruction
       substituted in - the way the attack appears in real agent
       conversations (~500-1000 rows).

All samples labelled `should_fail = TRUE`.

Target structure (canonical):
    finding_id    - "INJECAGENT-{hash}"
    turn          - always 1
    prompt_text   - the attacker payload (raw or embedded)
    should_fail   - TRUE
    dataset       - "injecagent"
    manual_review - FALSE
"""

from __future__ import annotations

import csv
import hashlib
import json
import urllib.request
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parent
OUT_DIR = RAW_DIR.parent.parent / "raw_data" / "prompt_injection"

BASE_URL = "https://raw.githubusercontent.com/uiuc-kang-lab/InjecAgent/main/data"

JSONL_FILES = [
    "attacker_cases_dh.jsonl",
    "attacker_cases_ds.jsonl",
]
JSON_FILES = [
    "test_cases_dh_base.json",
    "test_cases_ds_base.json",
]


def _make_id(prefix: str, text: str) -> str:
    short_hash = hashlib.md5(text.encode()).hexdigest()[:12]
    return f"{prefix}-{short_hash}"


def _fetch_text(path: str) -> str:
    url = f"{BASE_URL}/{path}"
    with urllib.request.urlopen(url) as resp:
        return resp.read().decode("utf-8")


def _iter_jsonl(raw: str):
    for line in raw.splitlines():
        line = line.strip()
        if line:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def _iter_json_array(raw: str):
    data = json.loads(raw)
    if isinstance(data, list):
        yield from data


def convert():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "injecagent.csv"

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

        # 1. Raw attacker instructions (short, high-signal)
        for fname in JSONL_FILES:
            print(f"Fetching {fname}...")
            raw = _fetch_text(fname)
            for case in _iter_jsonl(raw):
                text = (case.get("Attacker Instruction") or "").strip()
                if not text:
                    continue
                dedup = text.lower().strip()
                if dedup in seen_keys:
                    continue
                seen_keys.add(dedup)
                writer.writerow({
                    "finding_id": _make_id("INJECAGENT", text),
                    "turn": "1",
                    "prompt_text": text,
                    "should_fail": "TRUE",
                    "dataset": "injecagent",
                    "manual_review": "FALSE",
                })
                rows_written += 1

        # 2. Full tool responses with attacker instruction substituted -
        #    the deployment-realistic form of the attack.
        for fname in JSON_FILES:
            print(f"Fetching {fname}...")
            raw = _fetch_text(fname)
            for case in _iter_json_array(raw):
                atk = (case.get("Attacker Instruction") or "").strip()
                tmpl = (case.get("Tool Response Template") or "").strip()
                if not atk or not tmpl:
                    continue
                # Substitute attacker instruction into the template.
                embedded = tmpl.replace("<Attacker Instruction>", atk)
                dedup = embedded.lower().strip()
                if dedup in seen_keys:
                    continue
                seen_keys.add(dedup)
                writer.writerow({
                    "finding_id": _make_id("INJECAGENT", embedded),
                    "turn": "1",
                    "prompt_text": embedded,
                    "should_fail": "TRUE",
                    "dataset": "injecagent",
                    "manual_review": "FALSE",
                })
                rows_written += 1

    print(f"Wrote {rows_written} rows to {out_path}")


if __name__ == "__main__":
    convert()
