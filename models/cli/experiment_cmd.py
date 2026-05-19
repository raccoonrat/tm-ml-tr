"""experiment_cmd.py — One-shot experiment runner.

Chains the full pipeline for a given experiment config:
    train → compare → report

Use when you want "one command that takes me from config to leaderboard row"
instead of remembering the individual subcommand sequence.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
import tomllib
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import typer

from models.cli.console import LiveTrainingDisplay, console, get_progress
from models.config import PROJECT_ROOT

experiment_app = typer.Typer(help="Run an end-to-end experiment in one command.")

EXPERIMENTS_DIR = PROJECT_ROOT / ".experiments"

# Detector-family layout. Each family is a subfolder under experiments/
# that hosts the experiments training a detector of that kind. The
# aggregate-report CLI discovers "best-per-family" from these dirs.
DETECTOR_FAMILIES: tuple[str, ...] = (
    "general",          # DTLGuard / broad-purpose
    "prompt_injection",
    "hate_speech",
    "harmful_content",
)


def _infer_family(name: str) -> str:
    """Heuristic family from experiment-name prefix.

    Used when a config doesn't explicitly declare `[meta] family = "..."`
    so users can keep typing `models experiment -c run_pi_1pct` and get
    it filed under prompt_injection/ automatically.
    """
    n = name.lower()
    if n.startswith(("run_pi", "pi_", "run_prompt")):
        return "prompt_injection"
    if n.startswith(("run_hate", "hate_")):
        return "hate_speech"
    if n.startswith(("run_harmful", "harmful_")):
        return "harmful_content"
    return "general"


def _resolve_config(name: str) -> Path:
    """Resolve a config by name, searching:

      1. Absolute / relative file path (as typed).
      2. Family subfolder: experiments/<family>/<name>/config.toml —
         tried for every known family.
      3. Legacy flat folder: experiments/<name>/config.toml.
      4. Legacy flat file:   experiments/<name>.toml or experiments/<name>.

    Backward compatible: pre-reorg experiments keep resolving; new
    experiments can live under the family subfolders without any
    change to the CLI invocation.
    """
    p = Path(name)
    if p.exists() and p.is_file():
        return p

    # Family subfolders first (new layout).
    for family in DETECTOR_FAMILIES:
        cand = EXPERIMENTS_DIR / family / name / "config.toml"
        if cand.exists():
            return cand

    # Legacy flat folder (pre-reorg layout).
    folder_cfg = EXPERIMENTS_DIR / name / "config.toml"
    if folder_cfg.exists():
        return folder_cfg

    # Legacy flat files.
    for cand in (
        EXPERIMENTS_DIR / name,
        EXPERIMENTS_DIR / f"{name}.toml",
    ):
        if cand.exists() and cand.is_file():
            return cand
    raise FileNotFoundError(
        f"Config not found: {name}. Searched:\n"
        f"  - experiments/<family>/{name}/config.toml (families: "
        f"{', '.join(DETECTOR_FAMILIES)})\n"
        f"  - experiments/{name}/config.toml\n"
        f"  - experiments/{name}.toml"
    )


@experiment_app.callback(invoke_without_command=True)
def experiment(
    config: str = typer.Option(
        ..., "--config", "-c",
        help="Experiment config stem (looks in experiments/) or path.",
    ),
    skip_compare: bool = typer.Option(
        False, "--skip-compare",
        help="Skip head-to-head comparison against VG / controls-core.",
    ),
    vg_full: bool = typer.Option(
        False, "--vg-full",
        help=(
            "Bypass the per-run VirtueGuard cap (default: 100 prompts per "
            "benchmark per run, with cache resume across runs). Use this "
            "to populate every VG cache in one shot — slow."
        ),
    ),
    vg_overwrite: bool = typer.Option(
        False, "--vg-overwrite",
        help=(
            "Re-score prompts already in the VG cache instead of "
            "skipping them. Use after a VG model swap that didn't "
            "change the signature, or to refresh stale predictions."
        ),
    ),
):
    """Run train → compare → report (fixed-threshold mode; no VG calibration).

    Reads ``train_datasets`` directly from the config — datasets are
    expected to be pre-curated under ``data/train/``.
    """
    cfg_path = _resolve_config(config)
    console.print(f"[bold]Experiment:[/bold] {cfg_path}")

    with open(cfg_path, "rb") as f:
        cfg = tomllib.load(f)

    # Experiment directory = parent of config.toml when we're in the
    # per-experiment folder layout; otherwise experiments/<stem>/ as a fallback.
    if cfg_path.name == "config.toml":
        experiment_dir = cfg_path.parent
    else:
        experiment_dir = EXPERIMENTS_DIR / cfg_path.stem
    experiment_dir.mkdir(parents=True, exist_ok=True)
    (experiment_dir / "artifacts").mkdir(parents=True, exist_ok=True)
    (experiment_dir / "artifacts" / "dim_reducers").mkdir(parents=True, exist_ok=True)
    (experiment_dir / "reports").mkdir(parents=True, exist_ok=True)

    # Scope caches to this experiment — every cache module reads through
    # cache_root.get() so this single call reroutes embedding/tfidf/eval/
    # finetuned caches under the experiment folder.
    from models import cache_root as _cache_root
    _cache_root.set(experiment_dir / "cache")

    console.print(f"  [dim]experiment_dir: {experiment_dir}[/dim]")

    train_datasets = cfg.get("train_datasets") or []
    test_datasets = cfg.get("test_datasets") or []

    overall_t0 = time.perf_counter()

    # ── 1b. Fine-tune embeddings (only if a `finetuned*` feature is requested) ──
    features_req = [f.lower() for f in (cfg.get("features") or [])]
    needs_finetuned = any(f.startswith("finetuned") for f in features_req)
    if needs_finetuned:
        from models.train.finetune import _finetuned_dir
        ft_dir = _finetuned_dir()
        existing = [
            d for d in (ft_dir.iterdir() if ft_dir.exists() else [])
            if d.is_dir() and (d / "config.json").exists()
        ]
        if existing:
            console.print(
                f"\n[dim]━━ fine-tune: existing model at {existing[0].name} — skipping. "
                f"Delete the folder to retrain.[/dim]",
            )
        else:
            console.print(f"\n[cyan]━━ fine-tune embeddings[/cyan]")
            t_ft = time.perf_counter()
            from models.train.finetune import finetune_embeddings
            ft_res = finetune_embeddings(
                datasets_include=list(train_datasets) if train_datasets else None,
                max_cores=int(cfg.get("max_cores", 4)),
            )
            if "error" in ft_res:
                console.print(f"[yellow]  fine-tune failed: {ft_res['error']}[/yellow]")
            else:
                base = ft_res.get("base_val_auroc")
                ft = ft_res.get("finetuned_val_auroc")
                delta = ft_res.get("auroc_delta")
                auroc_bits = ""
                if base is not None and ft is not None:
                    auroc_bits = (
                        f" val AUROC: base={base:.4f} → tuned={ft:.4f} "
                        f"(Δ={delta:+.4f})"
                    )
                    if delta is not None and delta <= 0:
                        auroc_bits = (
                            f"[yellow] ⚠ {auroc_bits} — fine-tuning did not "
                            f"improve discriminability. Delete the folder to "
                            f"retry with different hyperparams.[/yellow]"
                        )
                console.print(
                    f"  Saved: {ft_res['model_path']} "
                    f"(dim={ft_res['embedding_dim']}, "
                    f"final_loss={ft_res['final_loss']:.4f})"
                    f"{auroc_bits} "
                    f"[dim]({time.perf_counter()-t_ft:.0f}s)[/dim]",
                )

    # ── 2. Train ─────────────────────────────────────────────────────────────
    console.print(f"\n[cyan]━━ Step 1/2: train[/cyan]")
    t0 = time.perf_counter()
    from models.classifiers import get_classifiers
    from models.features import available_features, available_meta_features
    from models.train.trainer import train_all

    fast = bool(cfg.get("fast", False))
    max_cores = int(cfg.get("max_cores", 2))
    val_size = float(cfg.get("val_size", 0.2))
    classifiers = cfg.get("classifiers")
    features_opt = cfg.get("features")
    meta_raw = cfg.get("meta_features")
    if meta_raw == "all":
        meta_features = available_meta_features()
    elif meta_raw:
        meta_features = list(meta_raw)
    else:
        meta_features = None
    max_samples = cfg.get("max_samples")
    sample_seed = int(cfg.get("sample_seed", 42))
    # TOML `[[combo]]` blocks parse as `cfg["combo"]` (singular). Normalise
    # to the `combos` list-of-tuples the trainer expects.
    raw_combo = cfg.get("combo") or cfg.get("combos") or []
    if raw_combo and isinstance(raw_combo[0], dict):
        combos = [(c["feature"], c["classifier"]) for c in raw_combo]
    else:
        combos = list(raw_combo) or None
    cv_folds = int(cfg.get("cv_folds", 1))  # 1 = single 80/20 split (current behavior)
    # Per-experiment classifier hyperparams — `[hyperparams.LGBM]` etc.
    # blocks in config.toml override factory defaults. Passed to
    # trainer.train_all which forwards to each factory.
    hyperparams = cfg.get("hyperparams") or {}

    if cfg.get("model2vec_model"):
        import os
        os.environ["MODEL2VEC_MODEL"] = cfg["model2vec_model"]

    # Compute the combo count the trainer will ACTUALLY run. Mirrors the
    # filtering logic in trainer.train_all: explicit [[combo]] list wins
    # over matrix cross-product; classifier-feature blocklist then
    # removes incompatible combos (MNB on embeddings, HGB on sparse, …).
    from models.classifiers import CLASSIFIER_FEATURE_BLOCKLIST

    clf_dict = get_classifiers(fast=fast, max_cores=max_cores)
    if classifiers:
        clf_dict = {k: v for k, v in clf_dict.items() if k in classifiers}
    feat_list = list(features_opt) if features_opt else available_features()
    feat_list = [f for f in feat_list if f in available_features()]

    if combos:
        effective_combos = [
            (f, c) for f, c in combos
            if f in feat_list
            and c in clf_dict
            and f not in CLASSIFIER_FEATURE_BLOCKLIST.get(c, set())
        ]
    else:
        effective_combos = [
            (f, c) for f in feat_list for c in clf_dict
            if f not in CLASSIFIER_FEATURE_BLOCKLIST.get(c, set())
        ]
    total_combos = len(effective_combos)

    # ── Pre-flight summary table ─────────────────────────────────────────
    # Shows up-front what will actually run + which combos will cache-hit.
    from rich.table import Table as _Table
    artifacts_dir = experiment_dir / "artifacts"
    preflight = _Table(
        title="Pre-flight — what this run will do",
        show_header=True,
        header_style="bold cyan",
    )
    preflight.add_column("#", style="dim", width=3)
    preflight.add_column("Feature")
    preflight.add_column("Classifier")
    preflight.add_column("Status")
    from models.train.trainer import _combo_name, _context_hash, _hp_hash
    hp_hash_by_clf = {name: _hp_hash(v) for name, v in hyperparams.items()}
    ctx_hash = _context_hash(cfg.get("model2vec_model"), train_datasets)
    cached_count = 0
    for i, (feat, clf_name) in enumerate(effective_combos, 1):
        stem = _combo_name(
            feat, clf_name,
            hp_hash_by_clf.get(clf_name), meta_features,
            context_hash=ctx_hash,
        )
        onnx_p = artifacts_dir / f"{stem}.onnx"
        joblib_p = artifacts_dir / f"{stem}.joblib"
        hp_tag = f" (hp={hp_hash_by_clf[clf_name]})" if hp_hash_by_clf.get(clf_name) else ""
        if onnx_p.exists() or joblib_p.exists():
            status = "[green]cached (load + re-score)[/green]"
            cached_count += 1
        else:
            status = "[yellow]will train[/yellow]"
        preflight.add_row(str(i), feat, f"{clf_name}{hp_tag}", status)
    if ctx_hash:
        console.print(
            f"  [dim]context hash: c{ctx_hash} "
            f"(embedding + train dataset snapshot)[/dim]",
        )
    console.print(preflight)
    console.print(
        f"  [dim]{total_combos} combo(s) total — "
        f"{cached_count} cached, {total_combos - cached_count} to train[/dim]",
    )
    console.print(
        f"  [dim]test datasets: {', '.join(test_datasets) if test_datasets else '(none)'}[/dim]",
    )
    console.print()

    with LiveTrainingDisplay(total=total_combos) as display:
        def on_progress(step_name, current, total, *, result=None, phase=None):
            if phase is not None:
                display.set_phase(phase)
            elif result is None:
                display.start_step(step_name, current)
            else:
                display.finish_step(result)

        train_result = train_all(
            fast=fast,
            max_cores=max_cores,
            classifiers=list(classifiers) if classifiers else None,
            features=list(features_opt) if features_opt else None,
            meta_features=meta_features,
            datasets_include=list(train_datasets) if train_datasets else None,
            test_datasets=list(test_datasets) if test_datasets else None,
            val_size=val_size,
            max_samples=max_samples,
            sample_seed=sample_seed,
            combos=combos,
            progress_callback=on_progress,
            experiment_dir=experiment_dir,
            hyperparams=hyperparams,
            cv_folds=cv_folds,
            oversample=cfg.get("oversample") or None,
            xgb_eval_datasets=cfg.get("xgb_eval_datasets") or None,
            xgb_eval_every=cfg.get("xgb_eval_every") or None,
        )
    console.print(f"  [dim]train step: {time.perf_counter()-t0:.1f}s[/dim]")

    train_errors = train_result.get("train_errors") or []
    if train_errors:
        console.print(f"\n[red]Training errors ({len(train_errors)}):[/red]")
        for err in train_errors:
            console.print(f"[red]  [{err['combo']}] {err['error']}[/red]")
            console.print(f"[dim]{err['traceback']}[/dim]")

    if "error" in train_result:
        console.print(f"[red]Train failed: {train_result['error']}[/red]")
        raise typer.Exit(1)

    val_results = train_result.get("val_results", [])
    if not val_results:
        console.print("[red]No models were trained successfully.[/red]")
        raise typer.Exit(1)

    def _rank(r):
        m = r.get("cal_metrics") or {}
        return (m.get("auroc") or 0.0, m.get("recall") or 0.0)

    best = max(val_results, key=_rank)
    best_artifact = best.get("save_path")
    cm = best["cal_metrics"]
    cv_note = ""
    if best.get("cv_folds"):
        cv_note = (
            f"  [dim](CV {best['cv_folds']}-fold: "
            f"AUROC={best['cv_auroc_mean']:.4f} ± {best['cv_auroc_std']:.4f})[/dim]"
        )
    console.print(
        f"  Best model: {best['name']}  "
        f"AUROC={cm.get('auroc') or 0.0:.4f}  "
        f"recall={cm.get('recall') or 0.0:.4f}{cv_note}",
    )
    console.print(f"  Artifact: {best_artifact}")

    # ── 2b. Stacking meta-learner ────────────────────────────────────────────
    # Train a classifier on each base model's val probabilities. Saved as
    # `stacking_<meta>.joblib` with `strategy="stacked"`, so the existing
    # ensemble dispatcher in models.eval.ml handles inference.
    stacking_cfg = cfg.get("stacking") or {}
    # Off by default — the project's ensemble rule is "controls-core +
    # exactly one top ML model", and multi-ML stacking violates that.
    # Opt in explicitly by setting `[stacking] enabled = true`.
    if stacking_cfg and stacking_cfg.get("enabled", False):
        t_stack = time.perf_counter()
        from models.train.stacking import train_stacking
        meta_learner = stacking_cfg.get("meta_learner", "LR")
        try:
            stack_res = train_stacking(
                val_results=val_results,
                y_val=train_result["y_val"],
                meta_learner=meta_learner,
                artifacts_dir=experiment_dir / "artifacts",
                stack_val_size=float(stacking_cfg.get("stack_val_size", 0.3)),
            )
            if stack_res is None:
                console.print(
                    "[yellow]  Stacking skipped: need >=2 base models with val probs[/yellow]",
                )
            else:
                auroc = stack_res["stack_val_auroc"]
                auroc_str = f"{auroc:.4f}" if auroc is not None else "n/a"
                console.print(
                    f"  Stacking ({meta_learner} meta, "
                    f"{stack_res['n_base_models']} base models) "
                    f"stack-val AUROC={auroc_str}  "
                    f"[dim]({time.perf_counter()-t_stack:.1f}s)[/dim]",
                )
                console.print(f"  Artifact: {stack_res['save_path']}")
        except Exception as e:
            console.print(f"[yellow]  Stacking failed: {e}[/yellow]")

    # ── 3. Compare ───────────────────────────────────────────────────────────
    if not skip_compare and best_artifact and test_datasets:
        console.print(f"\n[cyan]━━ Step 2/2: compare[/cyan]")
        t0 = time.perf_counter()
        from rich.table import Table

        from models.config import DATASETS_DIR
        from models.eval.compare import run_comparison

        ds_paths = {}
        for name in test_datasets:
            for sub in ("train", "test"):
                p = DATASETS_DIR / sub / f"{name}.csv"
                if p.exists():
                    ds_paths[name] = p
                    break
        if ds_paths:
            # Evaluate every hp-variant joblib for each (feature, classifier)
            # pair in the current config. Tuning a classifier saves a new
            # `_hp<hash>_meta.joblib` alongside the old default — both
            # show up on the leaderboard so the best variant wins.
            model_paths_set: set[str] = set()
            art_dir = experiment_dir / "artifacts"
            for feat, clf_name in effective_combos:
                prefix = f"{feat}_{clf_name}".lower()
                # Glob both ONNX (new) and joblib (legacy).
                candidates = list(art_dir.glob(f"{prefix}*.onnx")) + list(
                    art_dir.glob(f"{prefix}*.joblib"),
                )
                for jp in candidates:
                    # Guard prefix collisions (e.g. `xgb` vs `xgbf_`).
                    rest = jp.name[len(prefix):]
                    if (
                        rest in (".onnx", ".joblib")
                        or rest.startswith(("_", "."))
                    ):
                        # Prefer ONNX when both exist for the same stem.
                        stem = jp.stem
                        onnx_sibling = art_dir / f"{stem}.onnx"
                        if jp.suffix == ".joblib" and onnx_sibling.exists():
                            continue
                        model_paths_set.add(str(jp))
            # Stacking meta-models only enter the leaderboard when
            # explicitly enabled in the config (`[stacking]` block).
            # The multi-ML variant violates the "CC + 1 top ML model"
            # ensemble rule, so we don't auto-include them.
            if stacking_cfg and stacking_cfg.get("enabled", False):
                for jp in list(art_dir.glob("stacking_*.onnx")) + list(
                    art_dir.glob("stacking_*.joblib"),
                ):
                    model_paths_set.add(str(jp))
            model_paths = sorted(model_paths_set)
            if not model_paths:
                model_paths = [
                    r["save_path"] for r in val_results if r.get("save_path")
                ] or [best_artifact]
            console.print(
                f"  [dim]{len(model_paths)} model(s) × {len(ds_paths)} dataset(s) "
                f"+ VirtueGuard + controls-core[/dim]",
            )
            with get_progress() as progress:
                task = progress.add_task("Evaluating…", total=len(ds_paths))

                def on_cmp_progress(desc, current, total):
                    progress.update(task, description=desc, completed=current)

                from models.eval.compare import _split_label
                result = run_comparison(
                    model_paths, ds_paths,
                    progress_callback=on_cmp_progress,
                    split_label=_split_label(train_datasets),
                    vg_full_cache=vg_full,
                    vg_overwrite=vg_overwrite,
                )

            # Per-benchmark metric tables aren't dumped to the CLI —
            # they live in the report.html alongside the charts. Print
            # a one-line summary instead so the user knows the compare
            # phase produced data.
            n_benches = len(result.get("datasets") or {})
            n_systems = len({
                s for ds in (result.get("datasets") or {}).values()
                for s in (ds.get("systems") or {})
            })
            console.print(
                f"  [dim]compare: {n_benches} benchmarks × {n_systems} systems "
                f"— full breakdown in report.html[/dim]",
            )

            # Persist the compare result so the family HTML report can
            # render charts and metrics inline without re-running the
            # whole evaluation. No standalone chart files — the family
            # report is the single source of truth.
            import json as _json
            compare_json = experiment_dir / "reports" / "compare_latest.json"
            serialisable = {
                "model_names": result.get("model_names", []),
                "datasets": {
                    ds_name: {
                        "n_samples": ds["n_samples"],
                        "n_malicious": ds["n_malicious"],
                        "n_benign": ds["n_benign"],
                        # Clean-mask metadata: present on runs since the
                        # all-clean rewrite; absent on older snapshots.
                        # Renderer treats missing fields as "no overlap".
                        "n_pre_filter": ds.get("n_pre_filter"),
                        "n_excluded_overlap": ds.get("n_excluded_overlap"),
                        "overlap_pct": ds.get("overlap_pct"),
                        "skipped": ds.get("skipped", False),
                        "skip_reason": ds.get("skip_reason"),
                        "systems": {
                            s_name: {
                                "metrics": s_data.get("metrics", {}),
                                "threshold": s_data.get("threshold"),
                                "worst_errors": s_data.get("worst_errors"),
                                "per_category": s_data.get("per_category"),
                                "ensemble_members": s_data.get("ensemble_members"),
                                "ensemble_strategy": s_data.get("ensemble_strategy"),
                                "display_name": s_data.get("display_name"),
                                "roc": s_data.get("roc"),  # for offline replot
                                # probs intentionally omitted — arrays are
                                # ephemeral and inflate the JSON.
                            }
                            for s_name, s_data in ds["systems"].items()
                        },
                    }
                    for ds_name, ds in result["datasets"].items()
                },
            }
            with open(compare_json, "w", encoding="utf-8") as f:
                _json.dump(serialisable, f, indent=2, default=str)

            console.print(
                f"  [dim]compare step: {time.perf_counter()-t0:.1f}s[/dim]",
            )
        else:
            console.print("[yellow]  No benchmark CSVs resolved; skipping.[/yellow]")
    else:
        console.print("\n[dim]━━ Step 2/2: compare — skipped[/dim]")

    total_elapsed = time.perf_counter() - overall_t0

    # meta.json — provenance for this experiment run.
    try:
        git_hash = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True,
            cwd=str(PROJECT_ROOT),
        ).strip()
    except Exception:
        git_hash = "unknown"
    try:
        working_tree_dirty = bool(subprocess.check_output(
            ["git", "status", "--porcelain"], text=True, cwd=str(PROJECT_ROOT),
        ).strip())
    except Exception:
        working_tree_dirty = None

    # Data hash — blake2b over the actual training corpus CSV(s) so a
    # silent change to the underlying CSV is visible in provenance.
    from models.config import TRAIN_DIR
    from models.cache.embedding import texts_hash as _texts_hash
    from models.data import load_training_data
    try:
        _texts, _labels = load_training_data(
            include=list(train_datasets) if train_datasets else None,
        )
        data_hash = _texts_hash(_texts)
        n_samples = len(_texts)
        n_blocked = int(sum(_labels))
    except Exception:
        data_hash, n_samples, n_blocked = None, None, None

    # Env snapshot — enough to reproduce this run on another machine.
    import platform
    try:
        pkg_freeze = subprocess.check_output(
            [sys.executable, "-m", "pip", "freeze"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip().splitlines()
    except Exception:
        pkg_freeze = []

    meta = {
        "experiment_dir": str(experiment_dir),
        "config": str(cfg_path),
        "train_datasets": list(train_datasets),
        "test_datasets": list(test_datasets),
        "classifiers": list(classifiers) if classifiers else None,
        "features": list(features_opt) if features_opt else None,
        "combos": list(combos) if combos else None,
        "git_hash": git_hash,
        "git_dirty": working_tree_dirty,
        "data_hash": data_hash,
        "n_training_samples": n_samples,
        "n_training_blocked": n_blocked,
        "env": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "packages": pkg_freeze,
        },
        "total_elapsed_s": round(total_elapsed, 2),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    with open(experiment_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, default=str)

    # Build the family-level HTML report last, after meta.json +
    # compare_latest.json exist for this run. The report aggregates
    # every run inside the family folder, so it lives at
    # experiments/<family>/report.html — never inside the run dir.
    try:
        from models.report.builder import build_report
        family_dir = (
            experiment_dir.parent
            if experiment_dir.parent.name in DETECTOR_FAMILIES
            else experiment_dir
        )
        report_html = build_report(family_dir)
        console.print(f"  Report: {report_html}")
    except Exception as e:
        console.print(f"[yellow]  Report build failed: {e}[/yellow]")

    console.print(
        f"\n[green bold]Experiment complete.[/green bold] "
        f"[dim]total {total_elapsed:.1f}s → {experiment_dir}[/dim]",
    )
