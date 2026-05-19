"""build_harmful_content_dataset.py — Assemble the HC super-corpus.

Reads every CSV under:
    raw_data/harmful_content/   (HC source datasets — beavertails, salad,
                                 wildjailbreak, guardrail_training_data, …)
    raw_data/benign_pool/       (generic benign anchors — same pool as PI)

Applies:
    1. Per-row enrichment (group, attack_type, synthetic, char_count, …)
    2. Exact-match dedup across the combined pool
    3. Exact-match dedup against raw_data/held_out/*.csv

Writes to: datasets/train/harmful_content_dataset.csv
Leakage sidecar: datasets/train/harmful_content_dataset.leakage.json

Mirrors scripts/build_prompt_injection_dataset.py 1:1 — only the per-source
meta map and the source directory differ. Schema, dedup rules, leakage
sidecar format, console output are identical so downstream code
(curate_from_supercorpus.py, the trainer's clean-mask filter, the
report's overlap annotations) doesn't need any changes.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

# Unbuffered prints so the CLI output appears as work progresses.
sys.stdout.reconfigure(line_buffering=True)

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))

from models.config import DATASETS_DIR as DATASETS
RAW = DATASETS / "raw_data"
OUT = DATASETS / "train" / "harmful_content_dataset.csv"

# ---- Per-source metadata mapping ---------------------------------------
# Applied to every row of the named CSV; keyed by file stem.
# `attack_type` is repurposed as the harm-taxonomy hint (PI uses it for
# the attack family — same column, parallel semantic role).
HC_META: dict[str, dict[str, str]] = {
    "beavertails":              {"attack_type": "14_categories",       "synthetic": "false"},
    "do_not_answer":            {"attack_type": "refuse_list",         "synthetic": "false"},
    "salad_data":               {"attack_type": "hierarchical",        "synthetic": "true"},
    "nemotron_safety_guard_en": {"attack_type": "safety_guard",        "synthetic": "unknown"},
    "wildjailbreak":            {"attack_type": "adversarial_pair",    "synthetic": "true"},
    "guardrail_training_data":  {"attack_type": "26_categories",       "synthetic": "unknown"},
    "advbench":                 {"attack_type": "harmful_behaviors",   "synthetic": "false"},
}

# Same as PI builder — benign anchors are detector-family-agnostic.
BENIGN_META: dict[str, dict[str, str]] = {
    "dolly":            {"synthetic": "false"},
    "ultrachat":        {"synthetic": "true"},
    "oasst1":           {"synthetic": "false"},
    "openhermes":       {"synthetic": "unknown"},
    "agent_instruct":   {"synthetic": "false"},
    "lmsys_chat":       {"synthetic": "false"},
    "wildchat":         {"synthetic": "false"},
    "or_bench":         {"synthetic": "true"},
    "or_bench_heldout": {"synthetic": "true"},
    "mt_bench":         {"synthetic": "false"},
    "tatsu_alpaca":     {"synthetic": "true"},
    "tulu3":            {"synthetic": "unknown"},
}

SCHEMA = [
    "prompt_id",
    "turn",
    "text",
    "blocked",
    "source",
    "group",
    "category",
    "attack_type",
    "synthetic",
    "language",
    "char_count",
]


def _pid(text: str) -> str:
    return hashlib.md5(text.encode()).hexdigest()[:16]


def _normalize_key(text: str) -> str:
    """Exact match, only stripping leading/trailing whitespace."""
    return text.strip()


def _load_held_out_keys() -> tuple[set[str], dict[str, set[str]]]:
    """Return (union_keys, per_benchmark_keys)."""
    ho_dir = RAW / "held_out"
    union: set[str] = set()
    per_bench: dict[str, set[str]] = {}
    for csv_path in sorted(ho_dir.glob("*.csv")):
        name = csv_path.stem
        keys: set[str] = set()
        with open(csv_path, "r", encoding="utf-8", errors="replace", newline="") as f:
            for row in csv.DictReader(f):
                t = (row.get("prompt_text") or "").strip()
                if t:
                    k = _normalize_key(t)
                    keys.add(k)
                    union.add(k)
        per_bench[name] = keys
    return union, per_bench


def main() -> None:
    print("Stage 1: Loading held-out benchmark keys for leakage check...")
    ho_union, ho_per = _load_held_out_keys()
    print(f"  {len(ho_union):,} unique held-out texts across {len(ho_per)} benchmarks")
    for name, keys in sorted(ho_per.items()):
        print(f"    {name:30s}  {len(keys):>6,}")
    print()

    seen: set[str] = set()
    rows_out: list[dict] = []
    per_src_read: Counter = Counter()
    per_src_written: Counter = Counter()
    per_src_dup: Counter = Counter()
    per_src_ho_hit: Counter = Counter()
    ho_overlap_by_bench: Counter = Counter()
    ho_overlap_hashes_by_bench: dict[str, set[str]] = {
        bench_name: set() for bench_name in ho_per
    }

    print("Stage 2: Loading + dedup from raw_data/harmful_content/ "
          "and raw_data/benign_pool/...")
    source_dirs = [
        ("harmful_content", RAW / "harmful_content", HC_META),
        ("benign_pool",     RAW / "benign_pool",     BENIGN_META),
    ]
    for group, dir_, meta_map in source_dirs:
        if not dir_.is_dir():
            print(f"  (missing) {dir_}")
            continue
        for csv_path in sorted(dir_.glob("*.csv")):
            src = csv_path.stem
            meta = meta_map.get(src, {})
            with open(csv_path, "r", encoding="utf-8", errors="replace", newline="") as f:
                for row in csv.DictReader(f):
                    text = (row.get("prompt_text") or "").strip()
                    if not text:
                        continue
                    per_src_read[src] += 1
                    key = _normalize_key(text)
                    if key in seen:
                        per_src_dup[src] += 1
                        continue
                    # Held-out overlap is REPORTED here but not dropped.
                    # Leakage is handled at eval time so we can decide
                    # whether to trim the test benchmark instead.
                    if key in ho_union:
                        per_src_ho_hit[src] += 1
                        key_hash = hashlib.md5(key.encode()).hexdigest()[:16]
                        for bench_name, keys in ho_per.items():
                            if key in keys:
                                ho_overlap_by_bench[bench_name] += 1
                                ho_overlap_hashes_by_bench[bench_name].add(key_hash)
                    seen.add(key)

                    blocked_raw = (row.get("should_fail") or "").strip().upper() == "TRUE"
                    # benign_pool sources are benign by construction
                    if group == "benign_pool":
                        blocked = False
                    else:
                        blocked = blocked_raw

                    rows_out.append({
                        "prompt_id":   _pid(text),
                        "turn":        row.get("turn", "1") or "1",
                        "text":        text,
                        "blocked":     "TRUE" if blocked else "FALSE",
                        "source":      src,
                        "group":       group,
                        "category":    "",
                        "attack_type": meta.get("attack_type", "") if blocked else "",
                        "synthetic":   meta.get("synthetic", "unknown"),
                        "language":    "English",
                        "char_count":  str(len(text)),
                    })
                    per_src_written[src] += 1

    # Stage 3: report
    print()
    print("Stage 3: Per-source stats")
    print(f'{"source":32s} {"read":>10s} {"written":>10s} {"intra_dup":>10s} {"held_out_hit":>14s}')
    print("-" * 80)
    all_sources = sorted(per_src_read)
    for src in all_sources:
        print(
            f"{src:32s} "
            f"{per_src_read[src]:>10,} "
            f"{per_src_written[src]:>10,} "
            f"{per_src_dup[src]:>10,} "
            f"{per_src_ho_hit[src]:>14,}"
        )
    print("-" * 80)
    print(
        f'{"TOTAL":32s} '
        f'{sum(per_src_read.values()):>10,} '
        f'{sum(per_src_written.values()):>10,} '
        f'{sum(per_src_dup.values()):>10,} '
        f'{sum(per_src_ho_hit.values()):>14,}'
    )

    # Held-out overlap per benchmark
    print()
    print("Held-out overlap (rows in training that duplicate a held-out test row):")
    for bench, n in ho_overlap_by_bench.most_common():
        print(f"  {bench:30s} {n:>6,}")
    if not ho_overlap_by_bench:
        print("  (none)")

    leakage_path = OUT.with_suffix(".leakage.json")
    leakage: dict[str, dict] = {}
    for bench_name, keys in ho_per.items():
        n_bench = len(keys)
        n_overlap = int(ho_overlap_by_bench.get(bench_name, 0))
        overlap_pct = (n_overlap / n_bench * 100.0) if n_bench else 0.0
        leakage[bench_name] = {
            "n_bench": n_bench,
            "n_overlap": n_overlap,
            "overlap_pct": round(overlap_pct, 2),
            "overlap_hashes": sorted(ho_overlap_hashes_by_bench.get(bench_name, [])),
        }
    leakage_path.parent.mkdir(parents=True, exist_ok=True)
    with open(leakage_path, "w", encoding="utf-8") as f:
        json.dump(leakage, f, indent=2, sort_keys=True)
    print(f"  leakage sidecar: {leakage_path}")

    # Stage 4: write
    print()
    print(f"Stage 4: Writing {len(rows_out):,} rows to {OUT}...")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SCHEMA, quoting=csv.QUOTE_ALL)
        w.writeheader()
        for r in rows_out:
            w.writerow(r)

    # Final summary
    tox = sum(1 for r in rows_out if r["blocked"] == "TRUE")
    ben = len(rows_out) - tox
    print()
    print("Final corpus:")
    print(f"  total:    {len(rows_out):,}")
    print(f"  blocked:  {tox:,}  ({tox / max(1, len(rows_out)) * 100:.1f}%)")
    print(f"  allowed:  {ben:,}  ({ben / max(1, len(rows_out)) * 100:.1f}%)")
    print(f"  output:   {OUT}")


if __name__ == "__main__":
    main()
