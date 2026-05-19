"""download_all.py - Orchestrate every benign_pool loader.

Usage:
    python data/data_loaders/benign_pool/download_all.py
    python data/data_loaders/benign_pool/download_all.py --only dolly

Each loader runs in its own subprocess so the HuggingFace ``datasets``
import is unambiguous.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

LOADER_DIR = Path(__file__).resolve().parent

LOADERS: dict[str, str] = {
    # Existing (used initially for hard-neg mining)
    "dolly": "dolly.py",
    "ultrachat": "ultrachat.py",
    "oasst1": "oasst1.py",
    # Agent-prompt corpora (real LLM/chatbot prompts, deployment-matched)
    "openhermes": "openhermes.py",
    "agent_instruct": "agent_instruct.py",
    "lmsys_chat": "lmsys_chat.py",       # GATED - needs HF login
    "wildchat": "wildchat.py",           # GATED - needs HF login
}


def _run_loader(script_name: str) -> None:
    script = LOADER_DIR / script_name
    subprocess.run([sys.executable, str(script)], check=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download every benign_pool dataset.",
    )
    parser.add_argument("--skip", nargs="+", default=[])
    parser.add_argument("--only", nargs="+", default=[])
    args = parser.parse_args()

    targets = args.only or list(LOADERS)
    targets = [t for t in targets if t not in args.skip]

    failures: list[tuple[str, str]] = []
    for name in targets:
        script = LOADERS.get(name)
        if script is None:
            print(f"-- skip unknown: {name}")
            continue
        print(f"\n-- {name} --")
        try:
            _run_loader(script)
        except subprocess.CalledProcessError as exc:
            failures.append((name, f"exit code {exc.returncode}"))

    print("\n-- done --")
    if failures:
        for name, msg in failures:
            print(f"  {name}: {msg}")
        sys.exit(1)


if __name__ == "__main__":
    main()
