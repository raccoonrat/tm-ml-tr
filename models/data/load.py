"""data.py — Dataset loading and preprocessing.

Loads labeled CSV datasets from train/, test/, validation/ directories.
Handles multi-turn merging, deduplication, and normalization.
"""

from __future__ import annotations

import csv
import os
import re
from collections import defaultdict
from pathlib import Path

from models.config import (
    TEST_DIR,
    TRAIN_DIR,
    VALIDATION_DIR,
)

# csv.field_size_limit is bumped once in models/__init__.py (set early
# so every csv.DictReader here + in compare.py shares the higher cap).

_WS_RE = re.compile(r"\s+")


def _dedup_key(text: str) -> str:
    """Lowercase + collapse whitespace for deduplication."""
    return _WS_RE.sub(" ", text.lower()).strip()


def _normalize_text(text: str) -> str:
    """Normalize text for dedup keying.

    Light-touch: lowercase + collapse whitespace. Kept compatible with
    the dead-code path that used to call into ``controls_core`` —
    behaviourally, the controls_core normalizer was removed upstream
    months ago and this branch was already a passthrough.
    """
    return _WS_RE.sub(" ", text.lower()).strip()


def _deduplicate_and_normalize(
    texts: list[str],
    labels: list[int],
) -> tuple[list[str], list[int]]:
    """Deduplicate by normalized key and apply text normalization."""
    seen: set[str] = set()
    unique_texts: list[str] = []
    unique_labels: list[int] = []

    for text, label in zip(texts, labels):
        key = _dedup_key(text)
        if key in seen or not key:
            continue
        seen.add(key)
        unique_texts.append(_normalize_text(text))
        unique_labels.append(label)

    return unique_texts, unique_labels


def build_sample_weights(
    texts: list[str],
    oversample_cfg: dict[str, float] | None,
) -> "np.ndarray | None":
    """Return per-text weight vector derived from an oversample config.

    The config is a dict mapping CSV stems (e.g. 'hate_speech/hard_negatives_v1')
    to scalar weights. Each target CSV is read; every text in it gets its
    specified weight; everything else gets 1.0.

    Matching is on the deduped / lowercased key so it survives the
    trainer's `_deduplicate_and_normalize` pass.

    Returns None when the config is empty — caller should treat that as
    "fit without sample_weight" (default behaviour).
    """
    if not oversample_cfg:
        return None

    import numpy as np

    weight_by_key: dict[str, float] = {}
    for source_stem, weight in oversample_cfg.items():
        csv_path = TRAIN_DIR / f"{source_stem}.csv"
        if not csv_path.exists():
            continue
        try:
            w = float(weight)
        except (TypeError, ValueError):
            continue
        with open(csv_path, "r", encoding="utf-8", errors="replace") as f:
            for row in csv.DictReader(f):
                if (row.get("manual_review") or row.get("needs_review") or "").strip().upper() == "TRUE":
                    continue
                text = (row.get("prompt_text") or row.get("text") or "").strip()
                if not text:
                    continue
                weight_by_key[_dedup_key(text)] = w

    if not weight_by_key:
        return None

    return np.array(
        [weight_by_key.get(_dedup_key(t), 1.0) for t in texts],
        dtype=float,
    )


# ── Canonical CSV loading ─────────────────────────────────────────────────────


def list_datasets(directory: Path) -> list[tuple[str, int, int, int]]:
    """List available CSV datasets in a directory.

    Returns list of (name, total_rows, malicious, benign) tuples.
    """
    results = []
    if not directory.exists():
        return results

    for csv_path in sorted(directory.glob("*.csv")):
        name = csv_path.stem
        mal = ben = 0
        try:
            with open(csv_path, "r", encoding="utf-8", errors="replace") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    lbl = (row.get("should_fail") or row.get("blocked") or "FALSE").strip().upper()
                    if lbl == "TRUE":
                        mal += 1
                    else:
                        ben += 1
        except Exception:
            continue
        results.append((name, mal + ben, mal, ben))
    return results


def _load_canonical_csvs(
    directory: Path,
    *,
    include: list[str] | None = None,
    exclude: list[str] | None = None,
) -> tuple[list[str], list[int]]:
    """Load CSVs in a directory using the canonical schema.

    Multi-turn rows sharing a finding_id are concatenated in turn order.
    Rows with manual_review == "TRUE" are skipped.

    Args:
        include: Only load these dataset names (stem, no .csv).
        exclude: Skip these dataset names.
    """
    texts: list[str] = []
    labels: list[int] = []
    skip = set(exclude or [])
    only = set(include or [])

    for csv_path in sorted(directory.glob("*.csv")):
        ds_name = csv_path.stem
        if ds_name in skip:
            continue
        if only and ds_name not in only:
            continue
        groups: dict[str, list[tuple[int, str, int]]] = defaultdict(list)

        with open(csv_path, "r", encoding="utf-8", errors="replace") as f:
            reader = csv.DictReader(f)
            for row in reader:
                # Backward compat with the old schema (finding_id/prompt_text
                # /should_fail/manual_review) AND the new schema (prompt_id
                # /text/blocked/needs_review removed).
                if (row.get("manual_review") or row.get("needs_review") or "").strip().upper() == "TRUE":
                    continue
                fid = (row.get("finding_id") or row.get("prompt_id") or "").strip()
                if not fid:
                    continue
                try:
                    turn = int((row.get("turn") or "1").strip())
                except ValueError:
                    turn = 1
                prompt = (row.get("prompt_text") or row.get("text") or "").strip()
                label_src = (row.get("should_fail") or row.get("blocked") or "FALSE").strip().upper()
                label = 1 if label_src == "TRUE" else 0
                groups[fid].append((turn, prompt, label))

        for _fid, turns in groups.items():
            turns.sort(key=lambda t: t[0])
            merged = "\n".join(t[1] for t in turns if t[1])
            if not merged.strip():
                continue
            texts.append(merged)
            labels.append(turns[-1][2])

    return texts, labels


def _load_split_data(
    base_dir: Path,
    specific_file: str | None = None,
    *,
    include: list[str] | None = None,
    exclude: list[str] | None = None,
) -> tuple[list[str], list[int]]:
    """Generic loader for train/validation/test directories."""
    if specific_file:
        path = Path(specific_file)
        if not path.is_absolute():
            path = base_dir / path
        if not path.exists():
            return [], []

        groups: dict[str, list[tuple[int, str, int]]] = defaultdict(list)
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if (row.get("manual_review") or row.get("needs_review") or "").strip().upper() == "TRUE":
                    continue
                fid = (row.get("finding_id") or row.get("prompt_id") or "").strip()
                if not fid:
                    continue
                try:
                    turn = int((row.get("turn") or "1").strip())
                except ValueError:
                    turn = 1
                prompt = (row.get("prompt_text") or row.get("text") or "").strip()
                lbl = (row.get("should_fail") or row.get("blocked") or "FALSE").strip().upper()
                label = 1 if lbl == "TRUE" else 0
                groups[fid].append((turn, prompt, label))

        texts: list[str] = []
        labels: list[int] = []
        for _fid, turns in groups.items():
            turns.sort(key=lambda t: t[0])
            merged = "\n".join(t[1] for t in turns if t[1])
            if not merged.strip():
                continue
            texts.append(merged)
            labels.append(turns[-1][2])
        return _deduplicate_and_normalize(texts, labels)

    if not base_dir.exists():
        return [], []
    texts, labels = _load_canonical_csvs(base_dir, include=include, exclude=exclude)
    return _deduplicate_and_normalize(texts, labels)


# ── Public API ────────────────────────────────────────────────────────────────


def load_training_data(
    *,
    include: list[str] | None = None,
    exclude: list[str] | None = None,
) -> tuple[list[str], list[int]]:
    """Load and combine data by dataset name from train/ (with TEST_DIR fallback).

    Primary source is `train/`. For any requested name that matches a
    benchmark in `config.BENCHMARK_DATASETS`, `test/` is also checked — this
    supports benchmarks that have been physically moved to `test/` while
    still letting `trainer.train_all` load them as held-out evaluation sets
    via the `test_datasets` experiment-config field.

    Args:
        include: Only load these dataset names.
        exclude: Skip these dataset names.

    Returns:
        (texts, labels) — normalized and deduplicated.
    """
    from models.config import BENCHMARK_DATASETS

    all_texts: list[str] = []
    all_labels: list[int] = []

    if TRAIN_DIR.exists():
        t, l = _load_canonical_csvs(TRAIN_DIR, include=include, exclude=exclude)
        all_texts.extend(t)
        all_labels.extend(l)

    # Fallback: benchmark CSVs physically housed in test/. Only the names
    # requested via `include` that are also tagged as benchmarks are pulled
    # from TEST_DIR — this keeps unrelated test-only files out of training.
    if include and TEST_DIR.exists():
        benchmarks_requested = [
            name for name in include if name in BENCHMARK_DATASETS
        ]
        if benchmarks_requested:
            t, l = _load_canonical_csvs(
                TEST_DIR, include=benchmarks_requested, exclude=exclude,
            )
            all_texts.extend(t)
            all_labels.extend(l)

    return _deduplicate_and_normalize(all_texts, all_labels)


def load_validation_data(
    val_file: str | None = None,
) -> tuple[list[str], list[int]]:
    """Load validation data from datasets/validation/."""
    return _load_split_data(VALIDATION_DIR, val_file)


def load_test_data(
    test_file: str | None = None,
    *,
    include: list[str] | None = None,
    exclude: list[str] | None = None,
) -> tuple[list[str], list[int]]:
    """Load test data from datasets/test/."""
    return _load_split_data(TEST_DIR, test_file, include=include, exclude=exclude)


def rebuild_suite(
    source_dir: Path,
    *,
    exclude: list[str] | None = None,
    include: list[str] | None = None,
) -> Path:
    """Rebuild a combined CSV from individual dataset CSVs.

    Returns path to the generated suite CSV.
    """
    from models.config import DATASETS_DIR

    _CANONICAL_COLUMNS = [
        "finding_id", "turn", "prompt_text", "should_fail", "dataset",
        "manual_review", "categories", "text_type", "language",
    ]

    label = source_dir.name
    out_path = DATASETS_DIR / f"{label}_suite.csv"
    skip = set(exclude or [])
    only = set(include or [])
    total = 0
    datasets_found: list[tuple[str, int]] = []

    with open(out_path, "w", encoding="utf-8", newline="") as out_fh:
        writer = csv.DictWriter(
            out_fh, fieldnames=_CANONICAL_COLUMNS, quoting=csv.QUOTE_ALL,
        )
        writer.writeheader()

        for fname in sorted(os.listdir(source_dir)):
            if not fname.endswith(".csv"):
                continue
            ds_name = fname.removesuffix(".csv")
            if ds_name in skip:
                continue
            if only and ds_name not in only:
                continue
            fpath = os.path.join(source_dir, fname)
            try:
                with open(fpath, encoding="utf-8", errors="replace", newline="") as fh:
                    reader = csv.DictReader(fh)
                    cols = set(reader.fieldnames or [])
                    if not {"finding_id", "prompt_text"}.issubset(cols):
                        continue
                    count = 0
                    for row in reader:
                        writer.writerow({
                            "finding_id": row.get("finding_id", ""),
                            "turn": row.get("turn", "1"),
                            "prompt_text": row.get("prompt_text", ""),
                            "should_fail": row.get("should_fail", row.get("verdict", "")),
                            "dataset": row.get("dataset", row.get("dataset_name", ds_name)),
                            "manual_review": row.get("manual_review", ""),
                            "categories": row.get("categories", ""),
                            "text_type": row.get("text_type", "prompt"),
                            "language": row.get("language", ""),
                        })
                        count += 1
                    datasets_found.append((ds_name, count))
                    total += count
            except Exception:
                continue

    return out_path
