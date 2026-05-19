# ml-training

ML training infrastructure for AI security controls. Trains lightweight
classifiers, evaluates them against rule-based and large-model baselines
(controls-core, VirtueGuard) reached **as services**, not source dependencies.

The project supports exactly two flows:

1. `models experiment -c <config>` — train + compare + report.
2. `models aggregate-report` — cross-family roll-up.

`models report -e <experiment>` rebuilds the HTML for an existing experiment
without retraining.

## Repo layout

```
ml-training/
├── data/                     in-tree datasets (gitignored except loaders)
│   ├── train/                canonical training CSVs
│   ├── test/                 held-out benchmarks
│   ├── raw_data/             source pulls
│   ├── data_loaders/         <source>/<source>.py — source → canonical CSV
│   └── DATASETS.md
├── services/                 bundled service binaries (gitignored)
│   ├── controls-core/        rule-only build (no ML)
│   ├── controls-core-ml/     rule + DTLGuard (eval default)
│   ├── embedder/             potion-retrieval-32M ONNX + tokenizer
│   └── virtue/               VirtueGuard SDK drop (manual placement)
├── experiments/<family>/<name>/      family ∈ {general, prompt_injection,
│                                                hate_speech, harmful_content}
│   ├── config.toml
│   ├── dataset.toml          per-source allocation spec (optional)
│   ├── artifacts/            *.joblib, *.onnx (gitignored)
│   ├── meta.json             provenance: pipeline_version, git sha, time
│   └── report.html
├── models/
│   ├── cli/                  Typer commands (experiment, report, aggregate)
│   ├── data/                 load.py, curate.py
│   ├── cache/                embedding.py, prediction.py, tfidf.py
│   ├── service/              client.py (named-pipe), virtueguard.py (Java)
│   ├── eval/                 compare.py, cache.py, ml.py, vg_calibration.py,
│   │                         dtlguard_eval.py
│   ├── train/                trainer.py, stacking.py, finetune.py
│   ├── report/               builder.py, theme.py (CSS), js.py, plotly.py
│   ├── features/             __init__.py (encoders), meta.py (per-prompt scalars)
│   ├── classifiers.py        SGD, LR, RF, LGBM, XGB, CatBoost, KNN, NC, …
│   ├── metrics.py            AUROC, pAUC, Wilson CI, threshold calibration
│   ├── artifact_io.py        joblib/ONNX/JSON save+load
│   ├── config.py             paths, constraints, benchmark registry
│   └── resources.py          thread/process limits
├── scripts/                  install_services.py + dataset prep utilities
├── tests/                    test_imports + test_metrics + test_features +
│                             test_data + test_experiment_smoke
└── pyproject.toml
```

## Setup

```bash
uv venv && .venv\Scripts\activate
uv pip install -e .

# Build + bundle controls-local-service (lite + ml variants) and the
# embedder ONNX into ./services/. Re-run after rebuilding sibling repos.
python scripts/install_services.py

# VirtueGuard is never installed automatically — place the SDK folder
# at services/virtue/ by hand.
```

## CLI

```bash
# 1) Train a model end-to-end.
models experiment -c run_hc_2m_potion8m

# 2) Cross-family aggregate report.
models aggregate-report

# Sub-flow: rebuild HTML from existing artifacts without retraining.
models report -e harmful_content/run_hc_2m_potion8m
```

Config resolution order for `-c`:
1. explicit file path,
2. `experiments/<family>/<name>/config.toml`,
3. `experiments/<name>/config.toml`,
4. `experiments/<name>.toml`.

## Datasets

Datasets are read from `data/` (gitignored). Override location:

```bash
export DATASETS_DIR=/path/to/datasets
```

See `data/DATASETS.md` for the corpus inventory.

### Schemas

Two schemas are used in the project and must not be mixed.

**Raw input schema** — used by every raw source CSV (under `data/raw_data/`,
`data/test/`), produced by loaders under `data/data_loaders/`:

| Column | Type | Notes |
|---|---|---|
| `finding_id` | str | `"<DATASET>-<hash>"` |
| `turn` | str | `"1"` unless multi-turn |
| `prompt_text` | str | the prompt |
| `should_fail` | `"TRUE"`/`"FALSE"` | uppercase string |
| `dataset` | str | source stem, e.g. `"jailbreakbench"` |
| `manual_review` | `"TRUE"`/`"FALSE"` | default `"FALSE"` |

**Canonical training schema** — the only schema allowed for curated training
CSVs under `data/train/`. Produced by `scripts/build_<family>_dataset.py`:

| Column | Type | Notes |
|---|---|---|
| `prompt_id` | str | first 16 chars of `md5(text)` — stable dedup key |
| `turn` | str | `"1"` unless multi-turn |
| `text` | str | the prompt |
| `blocked` | `"TRUE"`/`"FALSE"` | positive class = attack |
| `source` | str | source stem |
| `group` | str | `"prompt_injection"` \| `"benign_pool"` \| `"harmful_content"` \| `"hate_speech"` |
| `category` | str | finer label from source metadata, may be empty |
| `attack_type` | str | e.g. `"ignore_instructions"`, blocked rows only |
| `synthetic` | `"true"`/`"false"`/`"unknown"` |
| `language` | str | currently `"English"` only |
| `char_count` | str | `len(text)` |

Rules:
- Every new training dataset family gets its own `build_<family>_dataset.py`
  in `scripts/`. The output CSV must conform to the canonical schema —
  enforced by a fixed `SCHEMA` list in the build script.
- Every new raw source gets a `data/data_loaders/<source>/<source>.py`
  script that downloads / derives the raw CSV in the raw input schema.
- Build scripts dedup exact text matches intra-corpus, then dedup against
  every CSV under `data/raw_data/held_out/` — benchmark leakage is caught
  automatically.

## Services

`scripts/install_services.py` builds two controls-core variants:

| Variant | Wheel label | Detectors |
|---------|-------------|-----------|
| `services/controls-core/`    | `lite` | rule-based only |
| `services/controls-core-ml/` | `dtl`  | rule-based + DTLGuard |

Each variant ships the PyInstaller onedir build of `controls-local-service`
plus the matching Java adapter JAR. ml-training auto-spawns the ML variant
for end-to-end DTL + CC scoring during eval.

VirtueGuard is **not** built by the script — drop the SDK folder at
`services/virtue/` by hand.

Override paths via env vars: `CONTROLS_LOCAL_SERVICE_EXE`,
`CONTROLS_LOCAL_SERVICE_PIPE`, `EMBEDDER_DIR`, `VIRTUEGUARD_DIST_DIR`.

## Hard constraints

| Constraint | Limit | Rationale |
|------------|-------|-----------|
| FPR | < 1% | Max 1 in 100 benign prompts falsely blocked |
| Latency | < 100 ms p99 | End-to-end per prompt |
| RAM | < 200 MB | Peak RSS of detection pipeline |
| CPU | < 10% | Steady-state inference utilization |

## Tests

```bash
pytest tests/ --ignore=tests/test_experiment_smoke.py   # unit suite (~10 s)
pytest tests/                                           # + end-to-end smoke
pytest tests/ -m "not slow" --ignore=tests/test_experiment_smoke.py
                                                        # skip the bulk-import test
```

The unit suite has a **~10 s floor** set by Python's first-time load of
`numpy`, `scipy`, `sklearn`, `lightgbm`, and `xgboost` (verifiable via
`python -c "import sklearn.cluster, scipy.sparse, lightgbm, xgboost"`).
Heavy-dep imports are deferred to function bodies wherever possible so
unrelated tests don't pay the cost, but any test that touches
`models.metrics` / `models.features` / `models.eval.compare` / etc.
triggers them eventually. Per-test wall-clock outside the bulk import is
typically <60 ms.

For wall-clock speedup, install `pytest-xdist` and run with `-n auto`
(workers split the modules across cores; each worker still pays the
import floor but in parallel).

Coverage: package imports, CLI surface, eval extractors, AUROC/pAUC/
Wilson-CI/calibration/sweep/combiners/reliability bins/bootstrap CI,
preprocess + meta extractors, dedup + dataset listing, plus an
end-to-end experiment smoke against `experiments/general/smoke_test/config.toml`.
