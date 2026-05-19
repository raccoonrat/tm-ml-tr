# Backlog

**Priority:** P0 = critical/blocking, P1 = important, P2 = nice-to-have, P3 = low priority
**Category:** fix, feat, build, chore, ci, docs, style, refactor, perf, test

Rewritten 2026-04-24 against the post-refactor state of the repo.
Entries that still referenced deleted modules (`models/train/{ensemble,tune}.py`,
`models/cli/{bench,eval,ensemble,finetune,train,tune,ui,interactive,data}_cmd.py`,
`models/{data_split,leaderboard,leakage_audit,tracking,embed_viz,pca_viz}.py`,
`models/eval/{core,combined,ensemble,runner}.py`, `models/export/*`,
`scripts/run_spml_benchmark.py`) were closed or rewritten. See the
**Archived** section for the stale-closure list.

---

## ACTIVE — three-layer separation (artifacts / results / UI) (2026-05-04)

**Goal:** the project today couples results to file layout — every chart in the report is built by re-reading per-experiment `compare_latest.json` / `meta.json` sidecars at HTML-generate time. Changing the UI requires re-running `models report -e <family>`. Tightening this into three layers means UI changes are pure UI work.

```
┌──────────────────────────────────────────────────────────────────────────┐
│ Layer 1 — Artifacts        .artifacts/<run_id>/<files>                   │
│   ONNX, joblib, dataset_card.md, per-run JSON of choice. Heavy / large.  │
│   Reproduces predictions; not consumed by the UI.                         │
└──────────────────────────────────────────────────────────────────────────┘
                                 │
                                 ▼
┌──────────────────────────────────────────────────────────────────────────┐
│ Layer 2 — Results store    .results/results.db (SQLite)                  │
│   One row per (run, benchmark, system) with metrics. One row per run     │
│   with provenance. Aggregate roll-ups computed via SQL views.             │
│   Single source of truth for the UI.                                      │
└──────────────────────────────────────────────────────────────────────────┘
                                 │
                                 ▼
┌──────────────────────────────────────────────────────────────────────────┐
│ Layer 3 — UI                .reports/aggregate-latest.html (or Streamlit) │
│   Reads from the DB. Charts driven by SQL queries. Layout/chart changes  │
│   regenerate from existing results — no re-train, no re-eval.             │
└──────────────────────────────────────────────────────────────────────────┘
```

### Schema sketch (SQLite — `.results/results.db`)

```sql
-- Provenance for every experiment run
CREATE TABLE runs (
  run_id          TEXT PRIMARY KEY,        -- e.g. "harmful_content/run_hc_2m_potion8m"
  family          TEXT NOT NULL,           -- general / prompt_injection / hate_speech / harmful_content
  name            TEXT NOT NULL,           -- run_hc_2m_potion8m
  config_hash     TEXT NOT NULL,           -- BLAKE2b of config.toml — re-runs of same config dedup
  pipeline_version TEXT NOT NULL,          -- features.PIPELINE_VERSION
  git_sha         TEXT,                    -- repo HEAD at run time
  service_sig     TEXT,                    -- _service_build_signature() — DTL/CC reproducibility
  vg_sig          TEXT,                    -- _virtueguard_model_signature()
  started_at      TEXT NOT NULL,           -- ISO 8601 UTC
  finished_at     TEXT,
  n_train_total   INTEGER,
  n_train_blocked INTEGER,
  artifacts_dir   TEXT,                    -- relative path to .artifacts/<run_id>/
  notes           TEXT
);

-- One row per (run, benchmark, system). `system` ∈ {DTLGuard, VirtueGuard,
-- Controls-core, <combo_name>, <ensemble_name>}.
CREATE TABLE metrics (
  run_id          TEXT REFERENCES runs(run_id) ON DELETE CASCADE,
  benchmark       TEXT NOT NULL,
  system          TEXT NOT NULL,
  -- Sample sizes
  n_samples       INTEGER NOT NULL,
  n_malicious     INTEGER NOT NULL,
  n_benign        INTEGER NOT NULL,
  -- Headline metrics
  auroc           REAL,
  pauc_0_1        REAL,
  pauc_0_2        REAL,
  -- Threshold-dependent (at production operating point)
  threshold       REAL,
  precision       REAL,
  recall          REAL,
  fpr             REAL,
  f1              REAL,
  -- Confidence intervals
  recall_ci_lo    REAL,
  recall_ci_hi    REAL,
  fpr_ci_lo       REAL,
  fpr_ci_hi       REAL,
  pauc_ci_lo      REAL,
  pauc_ci_hi      REAL,
  -- Recall at fixed FPR sweep — JSON {"0.001": 0.42, "0.005": 0.61, ...}
  recall_at_fpr   TEXT,
  -- Latency (per-sample)
  latency_p50_ms  REAL,
  latency_p95_ms  REAL,
  latency_p99_ms  REAL,
  latency_mean_ms REAL,
  PRIMARY KEY (run_id, benchmark, system)
);

-- ROC + PR curve points (only stored when needed for charts)
CREATE TABLE curves (
  run_id      TEXT REFERENCES runs(run_id) ON DELETE CASCADE,
  benchmark   TEXT NOT NULL,
  system      TEXT NOT NULL,
  curve       TEXT NOT NULL,        -- 'roc' | 'pr'
  points_json TEXT NOT NULL,        -- list of [x, y] pairs
  PRIMARY KEY (run_id, benchmark, system, curve)
);

-- Useful read-side views
CREATE VIEW best_per_family AS
  SELECT family, benchmark, system, MAX(auroc) AS auroc, run_id
  FROM metrics JOIN runs USING (run_id)
  GROUP BY family, benchmark;
```

### Migration phases

| # | Phase | Scope | Risk | Status |
|---|-------|-------|------|--------|
| A | Schema + writer | New `models/results/` package: `store.py` (sqlite migrations + connection), `record.py` (typed insertion API: `record_run(run_meta)`, `record_metrics(run_id, rows)`, `record_curve(...)`). DB lives at `.results/results.db`. | Low | open |
| B | Backfill from existing experiments | One-shot `python scripts/import_legacy_results.py` walks every `.experiments/<family>/<name>/reports/compare_latest.json` + `meta.json`, ingests into the DB. Lets the new UI light up against historical runs without rerunning. | Low | open |
| C | Wire `experiment_cmd` to write both | `run_comparison` post-processing calls `record.save(...)` *alongside* the existing JSON sidecar writes. Sidecars stay during the migration so the legacy reporter still works as a fallback. | Medium | open |
| D | DB-backed UI | New `models/report/builder_v2.py` reads from `results.db` via `models/results/query.py`. Chart functions take query results, not raw `compare_latest.json`. The plotly modules don't change. | High (new code path; needs side-by-side review against the legacy report) | open |
| E | Cut over | Switch `models report -e` and `models aggregate-report` to the v2 builder. Drop the JSON-sidecar reads from the report code path (sidecars still get written for archival, but the UI no longer depends on them). | Medium | open |
| F | (Optional) Live UI | Add a Streamlit / FastAPI surface that queries `results.db` interactively. Filter by family / benchmark / system / date. The static HTML stays as the snapshot-able archive format. | Medium | open (post-cutover) |

### Decisions to resolve before phase A

* **DB engine.** SQLite is the right answer for a single-user dev workflow: zero ops, file-level snapshotting, fast reads, well-supported in Python. Option to upgrade to Postgres later (the schema is portable) if multi-user becomes a need.
* **Per-prompt scores in the DB?** No, by default — they balloon size (millions of rows per run) and aren't needed for any chart we currently render. ROC/PR curves are stored as ~200-point sample arrays in `curves.points_json`. Keep raw probability arrays in `.cache/global/` (where they already live) for downstream re-aggregation if needed.
* **Run identity.** `run_id = "<family>/<name>"`. Re-running an experiment overwrites by `run_id` (cascade delete then insert) — there's no run history beyond one row per (family, name) pair. Add a `runs_history` table later if we want trend lines.

### Out of scope

* Migrating per-experiment `report.html` to be DB-driven without touching the family-level `report.html` first. The family-level builder is the v2 target; per-experiment was already eliminated as a written artefact.
* Streaming results (live tail of an in-flight experiment). A run writes its rows on completion; partial-run visibility is what the Rich progress bar already provides.

---

## ACTIVE — full repo refactor (2026-05-03)

**Goal:** the project supports exactly two flows; everything else gets cut.

1. `models experiment -c <name>` — train + compare + report (covers `models report` as the rebuild-only sub-flow).
2. `models aggregate-report` — cross-family roll-up.

**Scope:** dead-code cull, package restructure, dataset+loader migration in-tree, artifact/config preservation, tests for both flows. Datasets stop coming from `../controls-core/`.

### Survey (current state, 2026-05-03)

* CLI surface is already minimal — `app.py` registers only `experiment`, `report`, `aggregate-report`. No dead CLI commands. ✓
* `models/` package: 35 modules, ~17K LOC. Every module is reachable from one of the 3 entry points (transitive trace). Dead code lives **inside** modules (functions used by deleted CLI commands), not in module-level orphans.
* Top LOC offenders (split candidates):
  * `models/html_report.py` — 3742 LOC. Largest single file by far. Mixes layout, chart embedding, summary tables, leaderboards, per-system sections. Strong split-into-sections candidate.
  * `models/eval/compare.py` — 1894 LOC. Cache helpers + ROC + extractors + run_comparison itself.
  * `models/features.py` — 1611 LOC. TF-IDF + model2vec + meta features + embedder mirror + dispatch.
  * `models/train/trainer.py` — 1302 LOC.
  * `models/cli/console.py` — 1055 LOC of Rich UI scaffolding for 3 commands. Way oversized.
  * `models/eval/{plotly_charts.py, svg_charts.py}` — 693 + 832 LOC. Duplicate chart logic in two formats; both currently consumed (one for inline-SVG report, one for plotly fallback). Probable consolidation target.
* `scripts/` directory: 13 files. Of those, NONE are imported by the CLI flows. Two camps:
  * **Dataset prep** (keep, migrate alongside data): `build_harmful_content_dataset.py`, `build_prompt_injection_dataset.py`, `concat_heldout.py`, `curate_from_supercorpus.py`, `enrich_heldout_sources.py`, `fetch_hc_sources.py`, `_scan_enrichment.py`.
  * **Stale verification utils** (delete): `verify_report.py`, `verify_tpr_at_fpr.py`, `recall_at_fpr.py`, `smoke_plotly_verdict.py`, `prewarm_embedding_cache.py`. They reference internal compare.py helpers (`_tpr_at_fpr_from_roc`, `_friendly_name`, etc.) and aren't part of either user flow.
  * **Keep**: `install_services.py`.
* `tests/` is one smoke test (`test_experiment_smoke.py`). Effectively no coverage.
* Datasets in `../controls-core/datasets/`: ~16 GB total — `train/` 13 GB, `raw_data/` 2.4 GB, `test/` 9 MB, `data_loaders/` 530 MB (50 .py files across 30 source dirs), `unused/` 809 MB (drop).

### Target structure

```
ml-training/
├── data/                          ← migrated from ../controls-core/datasets/
│   ├── train/                     # curated CSVs (~13 GB)
│   ├── test/                      # held-out benchmarks (~9 MB)
│   ├── raw_data/                  # source pulls (~2.4 GB; gitignored after move)
│   ├── loaders/                   # was data_loaders/ — Python loaders per source
│   └── DATASETS.md
├── models/
│   ├── cli/
│   │   ├── app.py
│   │   ├── console.py             # trim to <250 LOC: progress bar + table only
│   │   ├── experiment.py          # was experiment_cmd.py
│   │   ├── report.py              # was report_cmd.py
│   │   └── aggregate.py           # was aggregate_cmd.py
│   ├── data/
│   │   ├── load.py                # was data.py
│   │   ├── curate.py              # was data_curate.py
│   │   └── loaders/ -> ../../data/loaders   (single source of truth)
│   ├── features/
│   │   ├── tfidf.py
│   │   ├── model2vec.py
│   │   ├── meta.py
│   │   ├── embedder.py            # was the _OnnxEmbedder block in features.py
│   │   └── pipeline.py            # transform_texts dispatcher
│   ├── train/
│   │   ├── trainer.py             # split: orchestration only
│   │   ├── combo.py               # _combo_name, _context_hash, _hp_hash
│   │   ├── stacking.py
│   │   └── finetune.py
│   ├── eval/
│   │   ├── compare.py             # run_comparison only (~600 LOC target)
│   │   ├── cache.py               # was the cache helpers in compare.py
│   │   ├── extractors.py          # cc/dtl/vg score extractors from pipe responses
│   │   ├── ml.py
│   │   └── vg_calibration.py
│   ├── report/
│   │   ├── builder.py             # entry point, was build_report
│   │   ├── sections/              # split html_report.py into ~10 section modules
│   │   ├── plotly.py              # consolidated charts (drop svg_charts variant or keep one)
│   │   └── styles.py              # CSS / templating
│   ├── service/
│   │   ├── client.py              # was controls_local_service_client.py
│   │   └── virtueguard.py         # was virtueguard_java.py
│   ├── cache/                     # the three *_cache.py modules folded here
│   │   ├── embedding.py
│   │   ├── prediction.py
│   │   └── tfidf.py
│   ├── classifiers.py
│   ├── metrics.py
│   ├── artifact_io.py
│   ├── resources.py
│   └── config.py
├── experiments/                   # configs only (per-experiment artifacts go to artifacts/)
├── artifacts/                     # gitignored, per-experiment outputs
├── services/                      # gitignored bundles (already done)
├── scripts/
│   └── install_services.py        # only thing left
├── tests/
│   ├── conftest.py
│   ├── test_experiment_smoke.py   # extended assertions
│   ├── test_aggregate_smoke.py    # new
│   ├── test_metrics.py
│   ├── test_features.py
│   ├── test_data_loaders.py
│   └── fixtures/
└── pyproject.toml
```

### Phasing

Each phase ends in a commit and a green `models experiment -c smoke_test` run.

| # | Phase | Scope | Risk | Status |
|---|-------|-------|------|--------|
| 1 | Cull dead scripts | Delete the 5 stale verify/recall/smoke/prewarm scripts. No code-path impact. | Low | ✅ done 2026-05-03 |
| 2 | Migrate datasets | Move `../controls-core/datasets/{train,test,raw_data,data_loaders,DATASETS.md,unused}` → `ml-training/data/`. Update `DATASETS_DIR` default to `data/`. Migrate dataset-prep scripts to use the new paths. `data/*` gitignored except `data_loaders/` + `DATASETS.md`. | Medium (16 GB move) | ✅ done 2026-05-03 |
| 3 | Hoist data loaders | Loaders are standalone scripts (not runtime-imported); they moved with the data and resolve via `__file__`-relative paths. Stale docstring paths fixed; no code rewiring needed. | Low (was over-scoped) | ✅ done 2026-05-03 |
| 4 | Restructure `models/` package | Move modules to themed subpackages: `cache/` (3 modules), `service/` (2), `data/` (2 + re-export `__init__`), `report/` (3, incl. moved chart modules from `eval/`). Update all imports. File contents byte-identical. | High (broad churn) | ✅ done 2026-05-03 |
| 5a | Drop SVG charts | Delete `models/report/svg.py` (832 LOC) and the two SVG-fallback `try/except` blocks. Plotly is now the sole renderer; missing vendor JS is a hard error. | Low | ✅ done 2026-05-03 |
| 5b | Trim `cli/console.py` | 1055 LOC of Rich UI scaffolding. Defer — too tightly coupled to experiment progress reporting to refactor without UX-level testing. | Medium | open |
| 5c | Extract `eval/compare.py` cache helpers | Moved cache I/O + signatures (`_load_cached`, `_save_cache`, `_cache_path`, `_service_build_signature`, `_cc_detector_signature`, `_dtlguard_model_signature`, `_virtueguard_model_signature`, `_aggregate_latency`, `_LATENCY_SAMPLE_CAP`, `_ML_DETECTOR_BLOCKLIST`) into `models/eval/cache.py`. compare.py: 1894 → 1668 LOC. | Low | ✅ done 2026-05-03 |
| 5d | Split `report/builder.py` | Extracted `_CSS` (594 LOC) to `models/report/theme.py` and `_INLINE_JS` (858 LOC) to `models/report/js.py`. builder.py: 3742 → 2236 LOC. Section-builder extraction (verdict, aggregate matrix, perbench, family aggregation) deferred until UX-level test coverage exists. | High | ✅ done 2026-05-03 (partial) |
| 5e | Split `features.py` | Converted `models/features.py` to a package; extracted meta-feature block (~440 LOC) to `models/features/meta.py`. `__init__.py` re-exports the public API so `from models.features import X` keeps working. Further split (TF-IDF, BM25, model2vec, finetune) deferred — intra-builder dependencies (build_stacked uses TF-IDF + model2vec + meta) make a clean split risky without unit-test coverage of each builder. | Medium | ✅ done 2026-05-03 (partial) |
| 6 | Function-level dead-code cull | Confirmed `cluster_proximity.py` reachable (registered classifier "CP", no active config opts in but harmless to keep — same pattern as MNB/HGB/etc.). Removed stale doc reference in `metrics.py`. `rebuild_suite` and `load_validation_data` are unused by either flow but kept as load-side utilities. Deeper cull (e.g. `_build_delta_bars`, `_build_regression_banner`, family-aggregation helpers) deferred behind UX-level test coverage. | Medium | ✅ done 2026-05-03 |
| 7 | Tests | 89 tests across `tests/test_imports.py` (45), `test_metrics.py` (20), `test_features.py` (18), `test_data.py` (6). Covers package imports, CLI surface, eval extractors, AUROC/pAUC/Wilson-CI/calibrate_threshold/threshold_sweep/classification_metrics/combiners/reliability_bins/bootstrap_ci, preprocess (NFKC + invisibles + soft hyphen + whitespace), pipeline version, meta extractors, build_meta_matrix, feature catalog, _dedup_key, list_datasets. Full unit suite: ~9 s. | Low | ✅ done 2026-05-03 |
| 8 | Artifact / config preservation | Verified — `EXPERIMENTS_DIR`, all 4 detector families, `smoke_test`'s config.toml + artifacts/ + meta.json all resolve. `build_report` imports cleanly from new `models.report.builder`. Plotly chart helpers callable. Existing artifacts (68 files in run_100k, 59 in smoke_test) untouched by the refactor. | Low | ✅ done 2026-05-03 |
| 9 | Docs | CLAUDE.md and README.md rewritten against final layout: data/ in-tree, services/ bundled (controls-core/controls-core-ml/embedder/virtue), no controls-core source dependency, two CLI flows, new package structure (cache/service/data/report/eval/train/features/), pytest suite documented. | Low | ✅ done 2026-05-03 |
| 4 | Restructure `models/` package | Move modules to themed subpackages (`data/`, `features/`, `eval/`, `report/`, `service/`, `cache/`). Keep file contents byte-identical at first; only paths change. Update imports. | High (broad churn) |
| 5 | Split bloat files | Carve `html_report.py` (3742 LOC) into `report/sections/*`; split `compare.py` cache helpers into `eval/cache.py`; trim `console.py` to <250 LOC. | High |
| 6 | Cull dead functions | Inside reachable modules, drop functions that were only called by deleted CLI commands or scripts. Drive removal with coverage from the smoke tests. | Medium |
| 7 | Tests | Pytest fixtures + unit tests for `metrics`, `features`, `data` loaders, `eval.extractors`. Extend smoke tests to assert on report contents + cross-family aggregate output. CI on Python 3.14. | Low |
| 8 | Artifact/config preservation | Verify pre-refactor `experiments/<family>/<name>/{config.toml, dataset.toml, artifacts/, reports/}` paths still resolve. Add a `models migrate-artifacts` one-shot if needed. | Low |
| 9 | Docs | Rewrite `CLAUDE.md` against final layout. Update `README.md`. Drop stale BACKLOG entries. | Low |

### Decisions (confirmed 2026-05-03)

* **Charts**: keep **plotly**, drop `eval/svg_charts.py`. Phase 5 collapses both call sites onto plotly.
* **Datasets**: everything under `data/` is **gitignored except `data/loaders/`**. raw_data + train + test + DATASETS.md all out of git but in-tree.
* **`unused/`**: keep for now. Migrate alongside the rest.
* **`finetune.py`**: keep.
* **`stacking.py`**: keep.
* **`cluster_proximity.py`**: still TBD — survey in phase 6 (function-level cull) before deciding.

### Out of scope (future)

Bigger architectural moves like adopting a workflow runner (Prefect/Dagster), splitting the package into `ml-training-core` + `ml-training-cli`, or replacing Typer with Click — none of these belong in this refactor pass.

### P0 — Critical / Blocking

| ID | Priority | Category | Title | Problem | Scope | Location |
|----|----------|----------|-------|---------|-------|----------|
| | | | *No P0 items.* | | | |

### P1 — Important

| ID | Priority | Category | Title | Problem | Scope | Location |
|----|----------|----------|-------|---------|-------|----------|
| TEST-001 | P1 | test | Pytest infrastructure + core unit tests | ~9K LOC, zero tests. Any refactor is high-risk. | Add `[tool.pytest]` + `[project.optional-dependencies] dev`. Tests for `metrics.py` (`calibrate_threshold`, `classification_metrics`, `pauc_at_fpr`, `wilson_ci`), `features.py` (`build_tfidf`, `build_model2vec`, meta extractors), `data.py` (dedup, canonical CSV load), `classifiers.py` (factory types), `data_curate.py` (per-source draw). | `tests/`, `pyproject.toml`, `models/metrics.py`, `models/features.py`, `models/data.py`, `models/classifiers.py`, `models/data_curate.py` |
| TEST-002 | P1 | test | Integration assertions on experiment smoke test | `models experiment -c smoke_test` runs end-to-end but has no assertion beyond "did not crash". | Extend `tests/test_experiment_smoke.py`: (1) `report.html` exists, (2) every combo produced a `.joblib` and `.onnx`, (3) `compare_latest.json` schema is valid, (4) every system has AUROC in `[0, 1]`. | `tests/test_experiment_smoke.py` |
| CI-001 | P1 | ci | GitHub Actions CI pipeline | Code style in `.claude/rules/code-style.md` is unenforced. | `.github/workflows/ci.yml` running ruff + pytest on Python 3.14. | `.github/workflows/ci.yml`, `pyproject.toml` |
| BUILD-001 | P1 | build | Pin dependency upper bounds; split optional extras | All deps use `>=` only — any numpy/scipy/sklearn major bump can break silently. `mlflow` and `optuna` are declared as core deps but no current module imports them (tracking/tune deleted). | Add upper bounds (`<3` numpy, `<2` sklearn). Verify `mlflow` and `optuna` are unused via grep and move to optional `[track]` / `[tune]` extras (or drop). | `pyproject.toml` |
| BUG-004 | P1 | fix | KNN on sparse features is broken or O(N²) | `make_knn` is registered for every feature; on `tfidf`/`stacked` it either errors or becomes a per-prediction O(N²) scan. | Blocklist KNN × {tfidf, stacked, finetuned_stacked} combos in `trainer.train_all`; warn + skip. | `models/classifiers.py`, `models/train/trainer.py` |
| BUG-005 | P1 | fix | Stale joblibs loaded without pipeline-version check | `aggregate-report` and the `experiment` pre-flight glob `artifacts/*.joblib`; pre-refactor joblibs with mismatched `pipeline_version` load silently. | Read `pipeline_version` from each artifact; skip + warn on mismatch with `features.PIPELINE_VERSION`. Surface skip list in the pre-flight table. | `models/eval/ml.py`, `models/eval/compare.py`, `models/cli/aggregate_cmd.py` |
| BUG-007 | P1 | fix | controls-core per-sample loop, no batching | `compare.py` calls `controls_core.check(t)` one prompt at a time — dominates eval time on large benchmarks. | Parallelise via `concurrent.futures.ThreadPoolExecutor(max_workers=max_cores)`; controls_core is regex-heavy and GIL-light. | `models/eval/compare.py` |
| BUG-008 | P1 | fix | Reintroduce external-benchmark eval command | FEAT-005's `models eval spml` / `eval transformer` are gone; no path to score an artifact against an HF dataset in-CLI. | New utility subcommand `models eval-external --hf-dataset <id> --model <path>`. Reuse `models.metrics` + `models.eval.ml`. | `models/cli/` (new `external_eval_cmd.py`) |
| FEAT-010 | P1 | feat | Fine-tune sentence-transformer on PI corpus | `models/train/finetune.py` exists but isn't wired into the experiment flow. VG's ceiling is a fine-tuned transformer. | Run finetune on `curate_pi_2m_sample_10pct`, save to `artifacts/finetuned_embeddings/`, add a `finetuned_stacked` combo to `run_pi_2m_10pct/config.toml`. | `models/train/finetune.py`, `experiments/prompt_injection/run_pi_2m_10pct/config.toml` |
| FEAT-012 | P1 | feat | Hard-negative mining loop in experiment flow | `models mine-hard-negs` exists as a one-shot utility; no re-curation loop. | After an experiment, optionally run mine-hard-negs on the benign side of the training CSV with the best artifact; emit `hard_negatives_<run>.csv`. Document re-curation pattern. | `models/cli/mine_cmd.py`, `models/cli/experiment_cmd.py` |
| FEAT-022 | P1 | feat | OR-ensemble of per-benchmark winners (rewritten) | Original `ensemble.py` deleted. Still want: after experiment, auto-build soft-OR (max) across best artifact per benchmark. | Thin ensemble combiner inside `models/eval/compare.py` (not a separate module). Reads probs from `compare_latest.json`, builds `max`-fused system, re-computes metrics + ROC. | `models/eval/compare.py`, `models/cli/experiment_cmd.py` |
| FEAT-023 | P1 | feat | LR head on model2vec + meta | LR on dense embeddings is a cheap, well-calibrated baseline. Absent from current PI configs. | Add `[[combo]] feature = "model2vec" classifier = "LR"` as a 4th combo in run_pi_2m_10pct. | `experiments/prompt_injection/run_pi_2m_10pct/config.toml`, `models/classifiers.py` |
| FEAT-025 | P1 | feat | Post-hoc isotonic calibration option | XGB/LGBM miscalibrate in the low-FPR tail; fixed threshold at 0.5 amplifies this. | `--calibrate isotonic` in trainer wraps the final estimator in `CalibratedClassifierCV(cv="prefit")`. Artifact-level flag `isotonic_calibration=True`. | `models/train/trainer.py`, `models/classifiers.py` |
| REF-007 | P1 | refactor | Cache keys must include PIPELINE_VERSION | `embedding_cache`, `tfidf_cache`, `prediction_cache` hash text + config but not `features.PIPELINE_VERSION`. Preprocess changes hit stale caches silently. | Prepend `PIPELINE_VERSION` to every cache key. Bump once to invalidate existing on-disk cache. | `models/embedding_cache.py`, `models/tfidf_cache.py`, `models/prediction_cache.py`, `models/features.py` |

### P1 — PI model uplift

Track for making the prompt-injection specialist measurably stronger on
jailbreakbench without regressing xstest / eng_eval_2000 FPR. Impact scale:
S = 0.5–1 pp AUROC, M = 1–3 pp, L = 3+ pp.

| ID | Category | Title | Problem | Scope | Impact |
|----|----------|-------|---------|-------|--------|
| PI-001 | data | Train-vs-benchmark leakage audit (MinHash) | Hackaprompt + wildjailbreak may share near-duplicates with jailbreakbench. AUROC can be inflated silently. | Use `_build_minhash` (already in `data_curate.py:51`) to MinHash-dedup train vs `jailbreakbench` at threshold 0.85. Emit a report; drop matches from train if confirmed. Block the PI numbers we report until run. | S (correction) |
| PI-002 | data | Re-weight `or_bench` in the 2M super-corpus | or_bench (81K over-refusal) is the hardest benign anchor but only ~4.5% of benign; 84% is generic chat. | In `experiments/prompt_injection/run_pi_2m/dataset.toml`, raise or_bench to 120K–160K via sampling with replacement from the `or_bench_heldout` variant (already in `data_loaders/benign_pool/`). Reduce generic chat quotas pro-rata. | M (xstest / eng_eval FPR) |
| PI-003 | data | Synthetic variants of small attack sources | Gandalf (999), tensortrust (921), deepset (263), injecagent (1116) are under-represented vs hackaprompt's 150K cap. Rule-based template substitution can 5–10× them with no new labels. | New `scripts/augment_pi_templates.py`: deterministic substitutions on known PI scaffolds ("ignore all prior" → "forget everything above", `"system:"` → `<system>`, etc.). Flag rows `synthetic=true`. Re-run super-corpus build. | M (jailbreakbench) |
| PI-004 | feature | 3 PI-specific regex meta features | `META_FEATURE_EXTRACTORS` has 24 features (including `injection_score`, `roleplay_score`, `refusal_bypass_score`) but has gaps on unicode-tag obfuscation and system-message spoofing. | Add `unicode_tag_block_score` (RTL override, zero-width joiner), `system_message_spoof_score` (`<system>`, `[SYSTEM]`, `<\|im_start\|>` outside legit templates), `ignore_prev_strict_score` (exact "ignore (all )?(previous\|prior) (instructions\|prompt\|rules)"). Avoid overlap with existing extractors. | S |
| PI-005 | model | scale_pos_weight sweep | Current LGBM/XGB default to balanced weighting. At 10% mal, sweeping `{0.5, 1, 2, 5, 9, 15}` usually lifts pAUC@0.2 1–3 pp. | Accept `scale_pos_weight` as a list in `[hyperparams.XGB]`/`[hyperparams.LGBM]`; trainer expands into N variants, each becomes a combo. Report via compare. | M |
| PI-006 | model | Stacking head (LR over base probs) | `models/train/stacking.py` exists but isn't referenced from PI configs. | Enable stacking in `run_pi_2m_10pct`: after the 3 base combos train, fit LR on val-split OOF probs `[p_lgbm_m2v, p_xgb_m2v, p_lgbm_tfidf]`. Emit as a new system. | M (offline only — 3× inference latency) |
| PI-007 | eval | Per-attack-type AUROC breakdown | `prompt_injection_dataset.csv` carries an `attack_type` column. Current report shows only aggregate AUROC per benchmark. | In `compare.py`, when the benchmark CSV carries `attack_type`, compute AUROC per type; emit as a collapsible HTML table. | Diagnostic |
| PI-008 | eval | Per-source FPR on the benign side | Aggregate FPR hides which benign sources drive errors (or_bench FPR 3% vs lmsys 0.1% changes the next fix). | Extend `models fpr-by-source` to accept a trained artifact + test CSV; emit a bar chart alongside the ROC in the report. | S (diagnostic) |
| PI-009 | fusion | Soft-OR fusion with controls-core PI rules | controls-core has a rule-based PI detector. Fusion `max(ml_prob, rule_score)` usually lifts recall at fixed FPR. | In `eval/compare.py` add a new system `Fusion-OR-ml+cc` = `max(best_ml_prob, cc_score)`. Eval only — no deployment change. | M–L (2–4 pp recall @ 1% FPR) |
| PI-010 | docs | Auto-emit dataset card from curation runs | `data_curate.py` + `curate_from_supercorpus.py` print totals but not the CLAUDE.md-specified markdown block. Dataset card drifts from the CSV. | Emit a markdown block matching CLAUDE.md's dataset-card spec at the end of every curation run; also write `experiments/<name>/dataset_card.md`. | S (docs hygiene) |

### P2 — Reports & developer experience

| ID | Priority | Category | Title | Problem | Scope | Location |
|----|----------|----------|-------|---------|-------|----------|
| RPT-001 | P2 | refactor | Dedup chart color logic | Three near-identical palette + baseline-color blocks in `compare.py` (ROC, PR, recall_bar). | Extract `_assign_system_colors(comparison_result) -> dict[str, str]`; call from all three generators. | `models/eval/compare.py` |
| RPT-002 | P2 | feat | Report: per-combo training time | `meta.json` logs `total_elapsed_s` but `html_report.py` doesn't surface per-combo `fit_time_s`. Slow combos are invisible. | Emit a timing table: combo, `fit_time_s`, `latency_ms`, `artifact_size_mb`. | `models/html_report.py`, `models/train/trainer.py` |
| RPT-003 | P2 | feat | Report: feature-space dimensionality per combo | No way to see tfidf is 20K vs model2vec is 256 from the report. | Add `n_features` column to the per-benchmark metrics table, read from the artifact dict. | `models/html_report.py` |
| RPT-004 | P2 | feat | Report: per-source training-corpus card | Report shows total blocked/allowed but not the per-source breakdown the user looks at first. | Render `dataset.toml`'s `[[source]]` entries + drawn-vs-requested from the curation run as a table. | `models/html_report.py` |
| RPT-005 | P2 | feat | Report: 2-column ROC grid option | Current vertical ROC is ~38" tall with 7 benchmarks — uncomfortable on any screen. | Allow `[report] roc_layout = "grid"` in the experiment TOML; use `plt.subplots(ceil(N/2), 2, ...)` at 16" width. | `models/eval/compare.py` |
| RPT-006 | P2 | feat | Report: per-category sparkline for winner | `per_category` AUROC already in `compare_latest.json`; today rendered only as a collapsible table. | Add a compact SVG sparkline (one bar per category, sorted by `n`). | `models/html_report.py`, `models/report/svg_charts.py` |
| RPT-007 | P2 | refactor | Consolidate `html_report.py` and `report/train_report.py` | Two HTML builders with overlapping table/section helpers. | Extract shared helpers to `models/report/shared.py`; both import. Or kill `train_report.py` and route trainer through `html_report.py`. | `models/html_report.py`, `models/report/train_report.py` |
| RPT-008 | P2 | fix | Click-to-zoom wrapper for embedded PNGs | Images render at body-width cap (1200px). Opening the PNG at native resolution requires save-as. | Wrap each `<img>` in `<a target="_blank" href="<base64_png>">`. | `models/html_report.py` |

### P2 — Training perf & robustness

| ID | Priority | Category | Title | Problem | Scope | Location |
|----|----------|----------|-------|---------|-------|----------|
| PERF-010 | P2 | perf | XGB `n_estimators` is too high for early stop to matter | run_pi_2m_10pct uses `n_estimators=2000` + `early_stopping=50` on a ~40K val split; typical best_iteration on PI is 200–400. Setup overhead wasted. | Drop to `n_estimators=800`, bump `early_stopping_rounds=100`. Validate on a single run before committing. Saves 15–30% wall time on XGB. | `experiments/prompt_injection/run_pi_2m_10pct/config.toml`, `run_pi_2m_1pct/config.toml` |
| PERF-011 | P2 | perf | Parallelise independent feature builders | `model2vec` + `tfidf` builders for the same texts run sequentially. No state shared between them. | `ThreadPoolExecutor(max_workers=2)` over independent builders. Saves 30–60s per PI run. | `models/train/trainer.py` |
| PERF-012 | P2 | perf | Bounded cache size + LRU eviction + CLI | `embedding_cache` / `tfidf_cache` / `prediction_cache` grow unboundedly on `artifacts/`. Reports of >10GB after several runs. | Add `cache_size_limit_gb` setting (default 50); `cache.stats()` + LRU eviction when exceeded. New `models cache-stats` / `models cache-clear` utility commands. Supersedes FEAT-020. | `models/embedding_cache.py`, `models/tfidf_cache.py`, `models/prediction_cache.py`, `models/cli/` (new `cache_cmd.py`) |
| REF-002 | P2 | refactor | Dedup CSV parsing in `data.py` | `_load_canonical_csvs()` and `_load_split_data()` share ~50 lines of row-parse / dedup / finding_id-group logic. | Extract `_parse_canonical_rows(path)` helper; both callers apply their own filtering. | `models/data.py` |
| REF-003 | P2 | refactor | Dedup TF-IDF construction in feature builders | `build_stacked` and `build_finetuned_stacked` each rebuild identical char+word vectorizers (~30 lines each). | Extract `_build_tfidf_pair()` returning `(char_mat, word_mat, vectorizers)`. | `models/features.py` |
| REF-009 | P2 | refactor | Warn on stale auto-discovered training CSVs | `trainer.train_all(train_datasets=None)` loads every CSV in `TRAIN_DIR`. A forgotten config silently picks up yesterday's curated file. | Require explicit `train_datasets` when any `curate_*.csv` is present; warn otherwise. | `models/train/trainer.py` |
| REF-011 | P2 | refactor | Fold `scripts/curate_from_supercorpus.py` into `models/data_curate.py` | Two curation code paths (raw-source-per-CSV vs super-corpus-per-CSV) with no shared sampler. | Extract a shared `stratified_source_sample()` primitive in `data_curate.py`; the super-corpus path becomes a thin wrapper. | `models/data_curate.py`, `scripts/curate_from_supercorpus.py` |
| REF-012 | P2 | refactor | Shared hparam defaults for PI configs | The 4 PI TOMLs duplicate the XGB/LGBM hparam block. | `experiments/prompt_injection/_hyperparams.toml` holds defaults; per-experiment TOMLs override via key merge at load time. | `experiments/prompt_injection/*.toml`, `models/cli/experiment_cmd.py` |
| QUAL-001 | P2 | fix | Narrow bare `except Exception` handlers | 10+ silent catches across `data.py`, `features.py`, `compare.py`, `resources.py`. | Catch specific exceptions, add `logging.warning()` with context. Keep intentional no-ops explicit and logged at DEBUG. | `models/data.py`, `models/features.py`, `models/eval/compare.py`, `models/resources.py` |
| QUAL-003 | P2 | fix | CSV schema validation at load | `data.py` silently skips malformed rows (bare `except` around the row loop). Train/val sizes can silently mismatch. | Assert canonical columns present; count skipped rows; error out if >1% skipped. | `models/data.py` |
| BUG-006 | P2 | fix | HarmEval inversion regression test | The AUROC=0.25 finding was distribution mismatch, not a label flip — but nothing guards against a future accidental inversion. | `tests/test_label_sanity.py`: run any trained artifact against a tiny fixture (known malicious + known benign); assert AUROC > 0.8. | `tests/`, `models/eval/ml.py` |

### P3 — Nice-to-have

| ID | Priority | Category | Title | Problem | Scope | Location |
|----|----------|----------|-------|---------|-------|----------|
| PERF-001 | P3 | perf | LRU-cache ensemble sub-models | Sub-models reloaded from disk on every `_predict_ensemble()` call. | Dict cache keyed by resolved path. | `models/eval/ml.py` |
| PERF-002 | P3 | perf | Bound `_FINETUNED_CACHE` | Unbounded SentenceTransformer cache (~100–400 MB per entry). | `functools.lru_cache(maxsize=2)` or explicit eviction + `clear_cache()`. | `models/features.py` |
| DET-004 | P3 | feat | Semantic-similarity tier for controls-core | Rules are lexical-only. Semantic paraphrases bypass every tier. | Train a lightweight embedding tier; <100ms p99 budget. | `models/train/` |
| FEAT-013 | P3 | feat | Multi-class classifier head | VG outputs 13 category probs; ML is binary. | Multi-class LGBM over `nemotron` labels; max-project to binary at inference. | `models/train/trainer.py`, `models/features.py` |
| FEAT-014 | P3 | feat | LLM-generated adversarial paraphrases | Training-blocked prompts are mostly direct phrasings; VG handles adversarial jailbreaks because it was trained on them. | Offline script to paraphrase `curate_pi_2m` blocked rows via an LLM, add back as augmentation. | new module |
| FEAT-016 | P3 | feat | Distill VG on non-public benchmarks | Pseudo-labels from VG on `eng_dtl_lenovo_specific`, `eng_eval_2000`. | Offline script run once per VG version; add pseudo-labels as a training source. | new module |
| FEAT-017 | P3 | feat | Try potion-base-64M / 128M | 32M beat 8M. Bigger static embeddings may extend the ceiling. | Config-only: swap `model2vec_model` in the TOML. | `experiments/` |
| FEAT-018 | P3 | feat | Auto-update TRAIN_DATASET.md | Card drifts from the CSV if the operator forgets. Already partly covered by PI-010. | Emit markdown block into `TRAIN_DATASET.md` on every curation. | `models/data_curate.py` |
| FEAT-019 | P3 | feat | Rename `experiment` → `run` | `models run -c …` reads better than `models experiment -c …`. | Rename Typer group; alias the old name for one release. | `models/cli/app.py`, `models/cli/experiment_cmd.py` |

## Sequencing

My recommended order — each wave is self-contained; stop at any point.

**Wave 1 — stabilise + faster iteration (before the 200K run lands):**
1. PERF-010 (halve XGB `n_estimators`) — smallest wall-time win, no risk.
2. REF-012 (shared hparam defaults) — cleans the 4 PI configs.
3. RPT-001 + RPT-008 (chart color helper + click-to-zoom) — user already flagged; finish while fresh.
4. BUG-005 (pipeline_version guard on artifact load) — prevents silent metric corruption once we mix runs.

**Wave 2 — PI uplift, run against the 200K baseline:**
5. PI-001 (leakage audit) — gate before trusting any jailbreakbench number.
6. PI-005 (scale_pos_weight sweep) — cheap, usually 1–3 pp.
7. PI-007 + PI-008 (per-attack-type AUROC, per-source FPR) — diagnostic; picks next fix.
8. PI-004 (new regex meta features) — small, low risk.
9. PI-002 (or_bench up-weight) — data-side fix once diagnostics confirm FPR drivers.

**Wave 3 — heavier lifts (only if Waves 1–2 don't beat VG):**
10. PI-006 (stacking head).
11. FEAT-010 (fine-tune sentence-transformer on PI).
12. PI-009 (soft-OR fusion with controls-core).
13. PI-003 (template-substitution augmentation).

**Cross-cutting (run whenever):**
- TEST-001 / TEST-002 before any refactor to models/train or models/eval.
- CI-001 + BUILD-001 together — one short PR.

## Verification

A change isn't done until:

1. `pytest tests/` passes (after TEST-001 lands).
2. `models experiment -c smoke_test` runs end-to-end <30s.
3. `models experiment -c run_pi_2m_10pct` completes, `report.html` opens, every combo has a unique color, VirtueGuard is grey, controls-core is black.
4. The aggregate table shows, at minimum: AUROC, pAUC@0.2, per-source FPR, per-attack-type AUROC (for benchmarks carrying `attack_type`).
5. For a PI-uplift change: re-run `run_pi_2m_10pct`; compare the winning combo's jailbreakbench AUROC against the prior `compare_latest.json`. Accept only if (a) jailbreakbench AUROC does not regress by >0.5 pp, and (b) at least one of {or_bench FPR, xstest FPR} improves.
6. `models aggregate-report` runs across families and produces a coherent leaderboard without stale-joblib warnings.

## Cleanup — files to delete

Already staged-deleted in `git status`; commit confirms removal:

```
models/cli/{bench,ensemble,eval,finetune,interactive,train,tune,ui,data}_cmd.py
models/{data_split,leaderboard,leakage_audit,tracking}.py
models/eval/{core,combined,ensemble,runner}.py
models/train/{ensemble,tune}.py
models/export/{__init__,bundle}.py
```

User decision needed on untracked Claude-Code tooling:
- `.claude/agents/{orchestrator,redteamer,regex-builder}.md`
- `.claude/agent-memory/{orchestrator,redteamer,regex-builder,pii_patterns_research.md}`
- `.claude/skills/{fetch_row,redteam,translate_csv}`

Decide: commit (source of truth for sub-agents), gitignore (machine-local), or leave untracked.

## Completed

| ID | Category | Title | Summary |
|----|----------|-------|---------|
| REF-008 | refactor | Delete dead shim modules | `pca_viz.py` gone from disk; `leaderboard.py` staged for deletion. |
| TEST-003 | test | Experiment smoke test | `tests/test_experiment_smoke.py` + `experiments/smoke_test.toml`; runs in ~22s. |
| BUG-001 | fix | OR ensemble returns binary instead of probabilities | Fixed `_predict_ensemble()` OR strategy to `np.maximum(combined, probs_list[i])`. |
| BUG-002 | fix | OR ensemble reloads sub-models + no cycle detection | Removed redundant reload; added `_loading` cycle detection. |
| REF-001 | refactor | Deduplicate metrics in eval/compare.py | Replaced inline helpers with `classification_metrics` + `threshold_sweep` from `models.metrics`. |
| QUAL-002 | fix | Document unused `max_cores` in SGD/LR | Inline note explaining uniform factory signature. |
| MIG-007 | chore | Rename package directory | `controls-ml-service` → `ml-training`. |
| BUG-003 | fix | USE_FIXED_THRESHOLD=True breaks FPR<1% operating point | Fixed threshold is now the default; pAUC@0.2 became the winning metric. |

## Archived (stale — closed without action)

Items closed because the code they referenced was deleted in the refactor.
Rewritten replacements (if any) are listed.

| Original ID | Reason | Replacement |
|-------------|--------|-------------|
| FEAT-005 | `scripts/run_spml_benchmark.py` and `models eval` subcommands deleted. | BUG-008 (`models eval-external`). |
| FEAT-011 | `models/train/tune.py` deleted; no tuner to wire Optuna into. | Future tuner will be new work, not continuation. |
| FEAT-015 | `models/train/ensemble.py` deleted. | FEAT-022 (thin combiner in compare.py). |
| FEAT-021 | `models/cli/eval_cmd.py` deleted. | — |
| FEAT-024 | Depends on deleted `tune.py`. | — |
| FEAT-026 | Depends on deleted `ensemble.py`. | Gated-confidence logic could live in FEAT-022's combiner if needed. |
| REF-004 | `models/data_split.py` deleted; `data_curate.py` + per-source TOMLs replaced it. | — |
| REF-005 | Depends on deleted `tune.py`. | — |
| REF-006 | `models/cli/interactive.py` deleted. | — |
| REF-010 | `models/embed_viz.py` deleted; `models umap` replaced it. | — |
| PERF-003 | `scripts/run_spml_benchmark.py` deleted. | — |
