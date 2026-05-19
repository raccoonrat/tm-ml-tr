"""install_services.py — bundle external services into ./services/.

This project consumes three external services at runtime, all under
``services/`` (gitignored, never committed):

  ``services/controls-core/``       rule-detectors-only build (no ML)
  ``services/controls-core-ml/``    rule-detectors + DTLGuard build
  ``services/virtue/``              VirtueGuard SDK drop (manual placement)

Each ``controls-core[-ml]`` directory is a self-contained PyInstaller
onedir of ``controls-local-service`` plus the matching Java adapter
JAR. They never include VirtueGuard — that's a separate manually-placed
service drop.

This script automates the controls-core builds. Virtue is left
untouched (place the SDK folder under ``services/virtue/`` by hand).

Pipeline per variant:
  1. Build the controls-core wheel (``python build_wheels.py``) for
     the corresponding variant key (``lite`` or ``dtl``).
  2. Pin ``controls-local-service/pyproject.toml`` to that wheel.
  3. Run ``build_java_adapter.bat`` — produces the onedir EXE plus
     the fat JAR.
  4. Copy the onedir into ``services/<variant_dir>/``.
  5. Drop the matching Java adapter JAR alongside.

Usage:
    python scripts/install_services.py                    # build both variants
    python scripts/install_services.py --variants ml      # only the ml variant
    python scripts/install_services.py --skip-wheel-build # reuse existing wheels
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
SERVICES_DIR = REPO_ROOT / ".services"

# variant key → (controls-core wheel label, output dir under services/)
VARIANTS: dict[str, dict[str, str]] = {
    "noml": {"wheel_label": "lite", "out_dir": "controls-core"},
    "ml":   {"wheel_label": "dtl",  "out_dir": "controls-core-ml"},
}


def _run(cmd: list[str] | str, cwd: Path) -> None:
    """Run *cmd* in *cwd*, stream output, raise on failure."""
    print(f"  ▶ {cmd if isinstance(cmd, str) else ' '.join(cmd)}  (cwd={cwd})")
    result = subprocess.run(cmd, cwd=cwd, shell=isinstance(cmd, str))
    if result.returncode != 0:
        raise SystemExit(
            f"Command failed (exit {result.returncode}): {cmd}",
        )


def _copy_tree(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def _resolve_wheel(controls_core_src: Path, label: str) -> Path:
    """Find the most recent ``controls_core-*+<label>-*.whl`` in dist/."""
    pattern = f"controls_core-*+{label}-py3-none-any.whl"
    candidates = sorted(
        (controls_core_src / "dist").glob(pattern),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(
            f"No wheel matching {pattern} in {controls_core_src / 'dist'}. "
            "Run `python build_wheels.py` in controls-core first, or pass "
            "--no-skip-wheel-build."
        )
    return candidates[0]


def _set_wheel_pin(service_pyproject: Path, wheel_path: Path) -> str:
    """Rewrite the controls-core source pin in *service_pyproject*. Return original line."""
    text = service_pyproject.read_text(encoding="utf-8")
    pattern = re.compile(
        r'^controls-core\s*=\s*\{\s*path\s*=\s*"[^"]+"\s*\}\s*$',
        re.MULTILINE,
    )
    match = pattern.search(text)
    if match is None:
        raise RuntimeError(
            f"Could not find controls-core source pin in {service_pyproject}",
        )
    original_line = match.group(0)
    new_line = (
        f'controls-core = {{ path = "{wheel_path.resolve().as_posix()}" }}'
    )
    service_pyproject.write_text(text.replace(original_line, new_line), encoding="utf-8")
    return original_line


def _restore_wheel_pin(service_pyproject: Path, original_line: str) -> None:
    text = service_pyproject.read_text(encoding="utf-8")
    pattern = re.compile(
        r'^controls-core\s*=\s*\{\s*path\s*=\s*"[^"]+"\s*\}\s*$',
        re.MULTILINE,
    )
    text = pattern.sub(original_line, text, count=1)
    service_pyproject.write_text(text, encoding="utf-8")


def build_variant(
    variant: str,
    controls_core_src: Path,
    service_src: Path,
    *,
    skip_wheel_build: bool,
) -> None:
    """Build one controls-core variant and bundle it into ``services/``."""
    cfg = VARIANTS[variant]
    print(f"\n━━ variant: {variant} ({cfg['wheel_label']} wheel) ━━")

    if not skip_wheel_build:
        # Run via ``uv run`` so build_wheels.py executes inside
        # controls-core's own venv — its top-level ``import controls_core``
        # needs ``regex`` and other deps that ml-training's venv doesn't
        # carry now that we've dropped the controls-core dependency.
        _run(
            ["uv", "run", "python", "build_wheels.py", cfg["wheel_label"]],
            cwd=controls_core_src,
        )

    wheel = _resolve_wheel(controls_core_src, cfg["wheel_label"])
    print(f"  wheel: {wheel.name}")

    service_pyproject = service_src / "pyproject.toml"
    saved_pin = _set_wheel_pin(service_pyproject, wheel)
    try:
        # build_java_adapter.bat covers uv sync + pyinstaller + java JAR.
        _run("build_java_adapter.bat", cwd=service_src)

        onedir = service_src / "dist" / "controls-local-service"
        if not onedir.is_dir():
            raise RuntimeError(f"build did not produce {onedir}")
        out_dir = SERVICES_DIR / cfg["out_dir"]
        _copy_tree(onedir, out_dir)
        print(f"  ✓ onedir → {out_dir}")

        jar_dir = service_src / "java_adapter" / "target"
        fat_jars = sorted(jar_dir.glob("*-fat.jar"))
        if fat_jars:
            jar = fat_jars[-1]
            shutil.copy2(jar, out_dir / jar.name)
            print(f"  ✓ {jar.name} → {out_dir}")
        else:
            print(f"  ⚠ no Java adapter JAR found in {jar_dir} — skipping")
    finally:
        _restore_wheel_pin(service_pyproject, saved_pin)


_PLOTLY_URL = (
    "https://cdn.jsdelivr.net/npm/plotly.js-basic-dist@2.35.2/plotly-basic.min.js"
)


def install_plotly_vendor() -> None:
    """Download the plotly-basic bundle into ``models/vendor/``.

    The HTML report inlines this JS once per page. Vendored (not loaded
    from a CDN) so reports work offline and don't bake in a remote URL.
    Re-fetched here so a deleted ``models/vendor/`` is recoverable
    without leaving the repo.
    """
    import urllib.request

    dst = REPO_ROOT / "models" / "vendor" / "plotly-basic.min.js"
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        print(f"  ✓ plotly-basic.min.js already present at {dst}")
        return
    print(f"  fetching {_PLOTLY_URL} → {dst}")
    urllib.request.urlretrieve(_PLOTLY_URL, dst)
    size_mb = dst.stat().st_size / 1024 / 1024
    print(f"  ✓ wrote plotly-basic.min.js ({size_mb:.1f} MB)")


def install_embedder(controls_core_src: Path) -> None:
    """Copy the embedder ONNX + tokenizer into ``services/embedder``.

    The embedder is shared across both controls-core variants (same model)
    and is consumed in-process by ml-training's training pipeline, so it
    lives in its own service folder rather than inside a variant build.
    """
    src = (
        controls_core_src
        / "controls_core"
        / "preprocess"
        / "embedding"
        / "resources"
    )
    if not src.is_dir():
        print(f"  ⚠ embedder resources missing at {src} — skipping")
        return
    dst = SERVICES_DIR / "embedder"
    dst.mkdir(parents=True, exist_ok=True)
    onnx_files = sorted(src.glob("*.onnx"))
    tok = src / "tokenizer.json"
    if not onnx_files or not tok.exists():
        print(f"  ⚠ ONNX or tokenizer.json missing in {src} — skipping")
        return
    for f in onnx_files + [tok]:
        shutil.copy2(f, dst / f.name)
    print(f"  ✓ embedder ({onnx_files[0].name}, tokenizer.json) → {dst}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--controls-core-src",
        type=Path,
        default=REPO_ROOT.parent / "controls-core",
    )
    parser.add_argument(
        "--service-src",
        type=Path,
        default=REPO_ROOT.parent / "controls-local-service",
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=list(VARIANTS),
        default=list(VARIANTS),
        help="Which controls-core variants to build (default: all).",
    )
    parser.add_argument(
        "--skip-wheel-build",
        action="store_true",
        help="Reuse existing controls-core wheels in dist/ instead of "
             "rebuilding.",
    )
    args = parser.parse_args()

    SERVICES_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Installing services into {SERVICES_DIR}")

    for variant in args.variants:
        build_variant(
            variant,
            args.controls_core_src.resolve(),
            args.service_src.resolve(),
            skip_wheel_build=args.skip_wheel_build,
        )

    print("\n━━ embedder ━━")
    install_embedder(args.controls_core_src.resolve())

    print("\n━━ plotly vendor ━━")
    install_plotly_vendor()

    print("\nDone.")
    print(
        "VirtueGuard is not installed automatically — drop the SDK folder "
        f"under {SERVICES_DIR / 'virtue'} by hand."
    )


if __name__ == "__main__":
    main()
