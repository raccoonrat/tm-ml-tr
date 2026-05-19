# CLAUDE.md

## Overview

ML training infrastructure for AI security controls. Trains lightweight ML
classifiers and evaluates them against rule-based and large-model baselines
(controls-core, VirtueGuard) reached **as services**, not source dependencies.
This project does not import `controls_core` or reach into sibling repo trees
at runtime — see *Services* below.

## Two flows

```bash
pip install -e .

# 1) Train a model end-to-end (curate → train → compare → report).
#    -c resolves to experiments/<family>/<name>/config.toml,
#    experiments/<name>/config.toml, or an explicit file path.
models experiment -c run_hc_2m_potion8m

# 2) Cross-family aggregate report — discover detector artifacts, evaluate
#    on a common test suite, write a single self-contained HTML.
models aggregate-report

# Sub-flow of (1): rebuild HTML from existing artifacts without retraining.
models report -e harmful_content/run_hc_2m_potion8m
```

Anything outside these is intentionally absent. The CLI exposes only those
three commands; auxiliary `mine-hard-negs` / `fpr-by-source` / `umap` /
`focus-compare` / etc. were removed in the 2026-05-03 refactor.

## Repo layout

```
ml-training/
├── data/                     ← in-tree datasets (gitignored, except loaders)
│   ├── train/                # canonical training CSVs
│   ├── test/                 # held-out benchmarks
│   ├── raw_data/             # source pulls (re-fetched via data/data_loaders/*)
│   ├── data_loaders/         # standalone scripts: source → canonical CSV
│   └── DATASETS.md           # corpus inventory
├── services/                 ← bundled service binaries (gitignored)
│   ├── controls-core/        # rule-only build (no ML)
│   ├── controls-core-ml/     # rule + DTLGuard build (eval default)
│   ├── embedder/             # potion-retrieval-32M ONNX + tokenizer
│   └── virtue/               # VirtueGuard SDK drop (manual placement)
├── experiments/              ← per-experiment configs + outputs
│   └── <family>/<name>/      # family ∈ {general, prompt_injection,
│                             #          hate_speech, harmful_content}
├── models/
│   ├── cli/                  # app.py, console.py, experiment_cmd.py,
│   │                         # report_cmd.py, aggregate_cmd.py
│   ├── data/                 # load.py, curate.py
│   ├── cache/                # embedding.py, prediction.py, tfidf.py
│   ├── service/              # client.py (pipe), virtueguard.py (Java)
│   ├── eval/                 # compare.py, cache.py, ml.py,
│   │                         # vg_calibration.py, dtlguard_eval.py
│   ├── train/                # trainer.py, stacking.py, finetune.py
│   ├── report/               # builder.py, theme.py (CSS), js.py, plotly.py
│   ├── features/             # __init__.py (TF-IDF, BM25, model2vec, …),
│   │                         # meta.py (per-prompt scalar features)
│   ├── classifiers.py        # SGD, LR, RF, LGBM, XGB, CatBoost, KNN, NC, …
│   ├── metrics.py            # AUROC, pAUC, Wilson CI, threshold calibration
│   ├── artifact_io.py        # joblib/ONNX/JSON save+load
│   ├── config.py             # paths, constraints, benchmark registry
│   ├── resources.py          # thread/process limits
│   └── cluster_proximity.py  # multi-centroid density classifier
├── scripts/                  # install_services.py + dataset prep utilities
├── tests/                    # test_imports.py + test_metrics.py +
│                             # test_features.py + test_data.py +
│                             # test_experiment_smoke.py
└── pyproject.toml            # NO controls-core dep; service-only at runtime
```

## Services (no source dependencies)

```
python scripts/install_services.py
```

Builds two controls-core variants (rule-only `lite` wheel and `dtl` wheel
with DTLGuard), runs `build_java_adapter.bat` in the controls-local-service
sibling repo, and bundles the resulting onedir + Java adapter JAR into
`services/controls-core/` and `services/controls-core-ml/`. Also copies the
embedder ONNX + tokenizer into `services/embedder/`. **VirtueGuard is
never bundled by the script** — drop the SDK folder at `services/virtue/`
by hand.

ml-training auto-spawns `services/controls-core-ml/controls-local-service.exe`
over a Windows Named Pipe for end-to-end DTL + CC scoring during eval. The
pipe response (`ScanResult.detections`) carries every detector's match list;
client-side extractors in `models/eval/dtlguard_eval.py` and
`models/eval/compare.py` pull DTL prob / CC noisy-OR from the same scan.

Override paths via env vars: `CONTROLS_LOCAL_SERVICE_EXE`,
`CONTROLS_LOCAL_SERVICE_PIPE`, `EMBEDDER_DIR`, `VIRTUEGUARD_DIST_DIR`,
`DATASETS_DIR`.

## Datasets

In-tree under `data/` (gitignored — 16 GB). Refresh from source with
`python data/data_loaders/<source>/<source>.py`. **Always consult
`data/DATASETS.md`** before selecting datasets for training or evaluation;
update it when datasets are added, removed, or their status changes.

## Constraints

- Latency < 100 ms p99 — end-to-end per prompt
- RAM < 200 MB — peak RSS of detection pipeline
- CPU < 10% — steady-state inference utilization
- Never use `n_jobs=-1` — always use `config.DEFAULT_MAX_CORES` or the `--max-cores` flag
- Don't read `data/train/*.csv` directly in agent contexts — adversarial content triggers API 403 errors

## Comparison methodology

- **Detector contract**: every detector returns confidence + severity per
  match; only the scoring layer (`DTLScorer` in controls-core) computes the
  0–10 score and the BLOCK/ALLOW verdict. There is no per-detector
  threshold gate any more — `DecisionThreshold.LOW = 4.0` and the
  detector's `Severity` together define the operating point.
- **Threshold:** fixed at 0.5 for every ML system. No per-detector
  calibration. Flip `metrics.USE_FIXED_THRESHOLD = False` to re-enable
  FPR-based calibration.
- **Winning metric: AUROC.** Full-range AUROC is the primary selector.
  pAUC@0.2 and recall are reported as secondary signals.
- **Benchmark contamination:** VG was trained on public jailbreak/safety
  datasets. Most `config.BENCHMARK_METADATA` entries are tagged
  `public=True` — a win on purely-public benchmarks measures memorization,
  not generalization. Always include at least one `public=False` benchmark.
- **Training-data leakage:** `config.BENCHMARK_DATASETS` is unconditionally
  excluded from the training corpus by `trainer.train_all`.

## Rules

### Do

- Run `pytest tests/` (sub-second except for `test_experiment_smoke.py`)
  between any non-trivial code change in `models/`. The import smoke
  catches every refactor regression cheaply.
- Use `calibrate_threshold()` from `models.metrics` — never reimplement
  threshold calibration.
- **Never calibrate thresholds on more than 1,000 samples.**
  `calibrate_threshold()` caps at `metrics.CALIBRATION_SAMPLE_CAP = 1000`
  (stratified, seeded). For VG specifically, subsample BEFORE running
  ONNX inference — running VG on 200K val rows costs hours for ~no gain
  over 1K at FPR ≥ 0.1%.
- Always provide a **dataset card** when referring to a training / eval /
  subsample corpus. Card format:
  1. Total samples
  2. Count of blocked (malicious / `should_fail=TRUE`) vs allowed (benign)
  3. Same breakdown per source CSV (sorted by row count, descending)
  Lead with the total line; the per-source table follows. Re-derive the
  numbers each time (run the actual load pipeline) — don't quote stale
  counts from INSIGHTS / memory.

### Don't

- Don't commit model artifacts, datasets, or service binaries to git —
  `artifacts/`, `data/`, and `services/` are all gitignored.
- Don't import `controls_core` from `models/` — runtime access goes through
  the named-pipe service in `services/controls-core-ml/`. Build-time
  artifacts (the controls-core wheel) are produced by
  `scripts/install_services.py`, never imported here.
- Don't duplicate shared code — `metrics`, `features`, `classifiers` each
  have one canonical implementation.
