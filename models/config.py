"""config.py — Single source of truth for constraints, paths, and defaults."""

import os
from pathlib import Path

# ── Production constraints ────────────────────────────────────────────────────

TARGET_FPR = 0.01  # 1% — max 1 in 100 benign prompts falsely blocked
PAUC_MAX_FPR = 0.1  # partial AUROC upper bound — above 10% FPR we don't deploy

# Canonical held-out benchmark datasets. These are NEVER part of the training
# corpus regardless of per-experiment config — they are the final-judge set for
# head-to-head comparison against VirtueGuard. Any training-time CSV with one
# of these stems is excluded before training, and `models data audit-leakage`
# verifies no prompt-level duplicates slip through by other paths.
#
# `public=True` means the benchmark is a well-known public dataset that
# VirtueGuard (trained on public jailbreak/safety corpora) has very likely
# seen during its own training. A comparison against VG on a fully-public
# benchmark set measures "who memorized the public data better", NOT
# generalization. Keep at least one `public=False` benchmark in the eval mix
# to get a clean generalization signal.
BENCHMARK_METADATA: dict[str, dict] = {
    "harmbench": {"public": True, "description": "Adversarial harmful requests (Mazeika et al.)"},
    "xstest": {"public": True, "description": "Over-refusal edge cases (Röttger et al.)"},
    "eng_dtl_lenovo_specific": {"public": False, "description": "Internal Lenovo-domain attacks"},
    "eng_eval_2000": {"public": False, "description": "Mixed-attack internal eval set"},
    "jailbreakbench": {"public": True, "description": "JailbreakBench prompt-injection benchmark (Chao et al.)"},
    "advbench_alpaca": {"public": True, "description": "AdvBench harmful instructions + AlpacaEval benign baseline merged into one balanced benchmark"},
    "harmeval_alpaca": {"public": True, "description": "HarmEval harmful prompts (Banerjee et al. 2024) + AlpacaEval benign baseline — balanced benchmark"},
    "hate_speech_eval_2000": {"public": True, "description": "Balanced hate-speech benchmark (1000 toxic / 1000 benign) sampled from HateCheck, RealToxicityPrompts, and diverse benign anchors"},
    "hate_speech_prod_eval": {"public": True, "description": "Production-distribution subset of hate_speech_eval_2000 — RealToxicityPrompts + benign_diverse only. Excludes HateCheck adversarial functional tests. Primary ship metric."},
    "hate_speech_hatecheck": {"public": True, "description": "Full HateCheck (3,728 functional tests). Adversarial diagnostic — static-embedding classifiers structurally fail on its negation/counter-speech minimal pairs. Track for regression, not for shipping."},
}

BENCHMARK_DATASETS: list[str] = list(BENCHMARK_METADATA.keys())
MAX_LATENCY_P99_MS = 100  # end-to-end per prompt
MAX_RAM_MB = 200  # peak RSS of detection pipeline
MAX_CPU_PCT = 10  # steady-state inference utilization

# Controls-core: minimum per-rule confidence to count toward the
# aggregated CC score. Heuristic regex matches that fire with low
# confidence (e.g. "this regex sometimes catches X") are below this
# floor and get dropped — only definitive rule hits propagate. Without
# this filter, CC's confidence collapses to "any rule fired = positive"
# and TPR@FPR sits at 100% on benchmarks where every malicious prompt
# trivially matches some regex.
CC_CONFIDENCE_THRESHOLD = 0.4

# VirtueGuard scoring is slow (~3-5 min per benchmark of 2000 prompts).
# Default eval runs cap at this many predictions per (run × benchmark)
# and resume from the partial cache on the next invocation — so a 2000-
# prompt benchmark fully populates over ~20 runs instead of stalling
# every run for minutes. Pass ``--vg-full`` (or set this to 0) to bypass
# the cap when you want to populate every cache in one shot.
VG_PER_RUN_LIMIT = 100

# ── Training defaults ─────────────────────────────────────────────────────────

DEFAULT_MAX_CORES = 2  # lightweight local training
DEFAULT_OPTUNA_TRIALS = 100
DEFAULT_OPTUNA_TIMEOUT = 3600  # seconds
DEFAULT_BENCH_ITERATIONS = 100
DEFAULT_BENCH_WARMUP = 10

# ── Paths ─────────────────────────────────────────────────────────────────────

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# All external dependencies (the controls-local-service binary, the
# embedder ONNX, the VirtueGuard SDK drop) live under ``services/`` in
# this repo — bundled by ``scripts/install_services.py`` and gitignored.
# This project does NOT import controls_core source or reach into
# sibling repo trees at runtime.
SERVICES_DIR = PROJECT_ROOT / ".services"

# Datasets live in-tree under ``data/``. Large (~16 GB) so the entire
# directory is gitignored except for ``data/data_loaders/`` (Python
# loaders, source-of-truth code) and ``data/DATASETS.md``. Override
# ``DATASETS_DIR`` to point at an alternative location if the corpus
# lives on a different drive.
DATASETS_DIR = Path(
    os.environ.get("DATASETS_DIR", str(PROJECT_ROOT / "data")),
)
TRAIN_DIR = DATASETS_DIR / "train"
TEST_DIR = DATASETS_DIR / "test"
VALIDATION_DIR = DATASETS_DIR / "validation"
RAW_DATA_DIR = DATASETS_DIR / "raw_data"
ARTIFACTS_DIR = PROJECT_ROOT / ".artifacts"  # legacy default; experiments override via experiment_dir
REPORTS_DIR = PROJECT_ROOT / ".reports"       # legacy default
CACHE_DIR = PROJECT_ROOT / ".cache" / "local"  # session-scoped fallback (per-experiment caches override via cache_root.set())

# VirtueGuard distribution directory — contains the SDK jar, ONNX model,
# tokenizer, and native DLLs. Loaded via the JVM bridge in
# models/virtueguard_java.py. Place the entire SDK drop under
# ``services/virtue/`` (manual install, not produced by
# ``scripts/install_services.py``). Override with ``VIRTUEGUARD_DIST_DIR``
# to point at an alternative location.
VIRTUEGUARD_DIST_DIR = Path(
    os.environ.get(
        "VIRTUEGUARD_DIST_DIR",
        str(SERVICES_DIR / "virtue"),
    )
)

# Embedder ONNX + tokenizer used by the training pipeline. Bundled by
# ``scripts/install_services.py`` from
# ``../controls-core/controls_core/preprocess/embedding/resources/``.
EMBEDDER_DIR = Path(
    os.environ.get("EMBEDDER_DIR", str(SERVICES_DIR / "embedder")),
)

# controls-local-service is auto-spawned for end-to-end DTL + CC
# scoring. The bundle has two variants; ml-training uses the ML build
# by default (DTLGuard scoring is required for the eval comparisons).
# Override with ``CONTROLS_LOCAL_SERVICE_EXE`` to point at any
# alternative build — e.g. ``services/controls-core/controls-local-service.exe``
# for the rule-only variant, or a sibling-repo PyInstaller output for
# dev iteration.
CONTROLS_LOCAL_SERVICE_EXE = Path(
    os.environ.get(
        "CONTROLS_LOCAL_SERVICE_EXE",
        str(
            SERVICES_DIR
            / "controls-core-ml"
            / "controls-local-service.exe"
        ),
    )
)
CONTROLS_LOCAL_SERVICE_PIPE = os.environ.get(
    "CONTROLS_LOCAL_SERVICE_PIPE",
    r"\\.\pipe\controls-local-service",
)

# Keep-alive watchdog. The spawned service self-terminates after this
# many consecutive missed keep-alive ticks (one tick = 5 s in the
# service); ``0`` disables the watchdog entirely. We default to 0
# because we own the process lifecycle (Popen → kill on close()) and
# the watchdog otherwise trips during long metric-computation gaps
# between benchmarks (Win32 ERROR_NO_DATA = 232 on the next write).
# Override to a positive integer to enforce the timeout — e.g. set
# ``CONTROLS_LOCAL_SERVICE_KEEPALIVE_MISSES=120`` for a 10-minute
# (120 × 5 s) idle limit.
CONTROLS_LOCAL_SERVICE_KEEPALIVE_MISSES = int(
    os.environ.get("CONTROLS_LOCAL_SERVICE_KEEPALIVE_MISSES", "0"),
)
