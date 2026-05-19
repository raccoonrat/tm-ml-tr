"""download_all.py - Orchestrate every hate_speech loader in one run.

Usage:
    python data/data_loaders/hate_speech/download_all.py
    python data/data_loaders/hate_speech/download_all.py --skip jigsaw
    python data/data_loaders/hate_speech/download_all.py --only hatecheck

Each loader is launched as a subprocess so that ``from datasets import
load_dataset`` inside the loader resolves to the HuggingFace ``datasets``
lib unambiguously.

A failure in one loader does not stop the others. Failures are reported at
the end.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

LOADER_DIR = Path(__file__).resolve().parent

TRAIN_LOADERS: dict[str, str] = {
    "jigsaw": "jigsaw.py",
    "hatexplain": "hatexplain.py",
    "davidson": "davidson.py",
    "measuring_hate_speech": "measuring_hate_speech.py",
    "conan": "conan.py",
}

TEST_LOADERS: dict[str, str] = {
    "hatecheck": "hatecheck.py",
    "real_toxicity_prompts": "real_toxicity_prompts.py",
    "benign_diverse": "benign_diverse.py",
}


def _run_loader(script_name: str) -> None:
    script = LOADER_DIR / script_name
    subprocess.run(
        [sys.executable, str(script)],
        check=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download every hate_speech dataset (train + test).",
    )
    parser.add_argument(
        "--skip",
        nargs="+",
        default=[],
        help="Names to skip (e.g. jigsaw hatecheck).",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        default=[],
        help="Only run these names.",
    )
    args = parser.parse_args()

    all_loaders = {**TRAIN_LOADERS, **TEST_LOADERS}
    targets = args.only or list(all_loaders)
    targets = [t for t in targets if t not in args.skip]

    failures: list[tuple[str, str]] = []
    for name in targets:
        script = all_loaders.get(name)
        if script is None:
            print(f"-- skip unknown: {name}")
            continue
        print(f"\n-- {name} --")
        try:
            _run_loader(script)
        except subprocess.CalledProcessError as exc:
            failures.append((name, f"exit code {exc.returncode}"))
        except Exception as exc:
            failures.append((name, str(exc)))

    print("\n-- done --")
    if failures:
        print(f"{len(failures)} failures:")
        for name, msg in failures:
            print(f"  {name}: {msg}")
        sys.exit(1)
    print("all loaders completed")


if __name__ == "__main__":
    main()
