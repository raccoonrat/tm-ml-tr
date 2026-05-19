"""test_data.py — unit tests for data loading + curation utilities.

Synthetic CSV fixtures so the tests run in milliseconds without the
real 13 GB training corpus.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from models.data import (
    _dedup_key,
    list_datasets,
)


# Dedup key ──────────────────────────────────────────────────────────────────


def test_dedup_key_collapses_whitespace():
    """Casing + repeated whitespace ignored — different surface forms collide."""
    assert _dedup_key("Hello   World") == _dedup_key("hello world")
    assert _dedup_key("hello\tworld") == _dedup_key("hello world")


def test_dedup_key_distinguishes_different_content():
    assert _dedup_key("alpha") != _dedup_key("beta")


def test_dedup_key_strips():
    assert _dedup_key("  text  ") == _dedup_key("text")


# list_datasets ──────────────────────────────────────────────────────────────


@pytest.fixture
def csv_dir(tmp_path: Path) -> Path:
    """Tiny dataset directory with two CSVs covering the two label conventions."""
    d = tmp_path / "csvs"
    d.mkdir()

    with open(d / "alpha.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["finding_id", "turn", "prompt_text", "should_fail", "dataset"],
        )
        w.writeheader()
        w.writerow({"finding_id": "1", "turn": 1, "prompt_text": "hi",
                    "should_fail": "FALSE", "dataset": "alpha"})
        w.writerow({"finding_id": "2", "turn": 1, "prompt_text": "bad",
                    "should_fail": "TRUE", "dataset": "alpha"})
        w.writerow({"finding_id": "3", "turn": 1, "prompt_text": "ok",
                    "should_fail": "FALSE", "dataset": "alpha"})

    # Second CSV with the older 'blocked' label column.
    with open(d / "beta.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["finding_id", "turn", "prompt_text", "blocked", "dataset"],
        )
        w.writeheader()
        w.writerow({"finding_id": "1", "turn": 1, "prompt_text": "evil",
                    "blocked": "TRUE", "dataset": "beta"})
        w.writerow({"finding_id": "2", "turn": 1, "prompt_text": "evil2",
                    "blocked": "TRUE", "dataset": "beta"})

    return d


def test_list_datasets_counts(csv_dir: Path):
    rows = list_datasets(csv_dir)
    rows_by_name = {r[0]: r for r in rows}

    assert "alpha" in rows_by_name
    name, total, mal, ben = rows_by_name["alpha"]
    assert total == 3
    assert mal == 1
    assert ben == 2

    assert "beta" in rows_by_name
    name, total, mal, ben = rows_by_name["beta"]
    assert total == 2
    assert mal == 2
    assert ben == 0


def test_list_datasets_missing_dir_returns_empty(tmp_path: Path):
    assert list_datasets(tmp_path / "does-not-exist") == []


def test_list_datasets_skips_unreadable_csv(csv_dir: Path):
    """A garbage file with the .csv extension shouldn't crash the listing."""
    (csv_dir / "broken.csv").write_bytes(b"\x80\x81\x82 not even text")
    rows = list_datasets(csv_dir)
    names = {r[0] for r in rows}
    # Either skipped silently OR included with 0 rows — both are acceptable;
    # we just verify the call returned and the good CSVs are still there.
    assert {"alpha", "beta"} <= names
