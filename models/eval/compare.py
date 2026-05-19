"""compare.py — Side-by-side comparison of ML models vs VirtueGuard vs controls-core.

Evaluates on one or more datasets and produces metrics tables + ROC curves.
VirtueGuard and controls-core predictions are cached per dataset to avoid
re-running slow inference on every comparison.
"""

from __future__ import annotations

import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from models.config import (
    CC_CONFIDENCE_THRESHOLD,
    PAUC_MAX_FPR,
    TRAIN_DIR,
    VG_PER_RUN_LIMIT,
)
from models.cache.embedding import texts_hash
from models.eval.cache import (
    _ML_DETECTOR_BLOCKLIST,
    _LATENCY_SAMPLE_CAP,
    _aggregate_latency,
    _cache_path,
    _cc_detector_signature,
    _dtlguard_model_signature,
    _eval_cache_dir,
    _global_cache_dir,
    _load_cached,
    _save_cache,
    _service_build_signature,
    _virtueguard_model_path,
    _virtueguard_model_signature,
)
from models.eval.vg_store import VGPredictionStore, fill_lookups
from models.features import PIPELINE_VERSION
from models.eval.vg_calibration import (
    load_vg_calibration,
    virtueguard_raw_probs,
)
from models.eval.dtlguard_eval import (
    _load_dtlguard,
    dtl_prob_from_response,
    dtlguard_raw_probs,
    dtlguard_threshold,
)
from models.metrics import (
    bootstrap_ci,
    classification_metrics,
    paired_bootstrap_delta_pauc,
    pauc_at_fpr_with_ci,
    reliability_bins,
    threshold_sweep,
    wilson_ci,
)


# Sidecar emitted by scripts/build_prompt_injection_dataset.py listing the
# percentage of each held-out benchmark that is duplicated in the training
# super-corpus. Read once per chart-render pass and cached.
_LEAKAGE_SIDECAR = TRAIN_DIR / "prompt_injection_dataset.leakage.json"


def _load_leakage_sidecar() -> dict[str, dict]:
    """Return `{bench_stem: {overlap_pct, n_bench, n_overlap}}`.

    Silent-empty when the sidecar is absent — benchmarks just don't get
    annotated. Never raises on unexpected schema.
    """
    if not _LEAKAGE_SIDECAR.exists():
        return {}
    try:
        with open(_LEAKAGE_SIDECAR, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}


_CLEAN_MIN_SAMPLES = 20  # below this, clean-subset stats are too noisy


def _split_label(train_datasets: list[str] | None) -> str | None:
    """Short, human-readable label derived from a model's training corpus.

    Strips `curate_pi_` / `curate_` prefix from the first train dataset
    stem so a model trained on `curate_pi_1m_50_50` reads as `1m_50_50`
    in reports — far easier to scan than a 6-char hash.
    """
    if not train_datasets:
        return None
    stem = train_datasets[0]
    for prefix in ("curate_pi_", "curate_hate_speech_", "curate_"):
        if stem.startswith(prefix):
            return stem[len(prefix):]
    return stem


# Animal pool for the deterministic nickname suffix in friendly names.
# Hash → modulo gives a stable per-stem nickname, so the same model
# artifact always renders with the same animal across runs and reports.
_NICK_ANIMALS: tuple[str, ...] = (
    "dog", "cat", "fox", "owl", "bear", "lion", "deer", "wolf",
    "hawk", "frog", "mole", "seal", "swan", "tiger", "panda", "otter",
    "eagle", "koala", "llama", "rabbit", "kiwi", "sloth", "lynx", "mink",
    "hare", "mouse", "snake", "dove", "falcon", "crow", "raven", "lark",
    "wren", "finch", "puma", "boar", "ibex", "yak", "bison", "moose",
    "stag", "doe", "ferret", "weasel", "marten", "stoat", "chinchilla",
    "lemur", "tapir", "okapi", "bobcat", "jackal", "coyote", "dingo",
    "hyena", "leopard", "cheetah", "jaguar", "ocelot", "serval", "caracal",
)


def _animal_for(stem: str) -> str:
    """Deterministic animal nickname for a model stem (stable across runs)."""
    import hashlib
    h = int(hashlib.blake2b(stem.encode("utf-8"), digest_size=4).hexdigest(), 16)
    return _NICK_ANIMALS[h % len(_NICK_ANIMALS)]


# Family slug (path component under experiments/) → short tag for the
# friendly name. Unknown families fall back to "x".
_FAMILY_SHORT: dict[str, str] = {
    "prompt_injection": "pi",
    "harmful_content": "hc",
    "hate_speech": "hs",
    "general": "gen",
}


def _family_from_path(path) -> str | None:
    """Extract detector family from an artifact path:
    ``experiments/<family>/<run>/artifacts/<stem>.joblib`` → ``<family>``.
    Returns None when the path doesn't fit that layout (no panic — we
    fall back to a generic family tag in the friendly name).
    """
    try:
        parts = Path(path).resolve().parts
    except OSError:
        return None
    if ".experiments" not in parts:
        return None
    idx = parts.index(".experiments")
    if idx + 1 >= len(parts):
        return None
    return parts[idx + 1]


# Token tables for parsing the (classifier, preprocess) pair from a
# model stem. Order matters — first match wins, so put more-specific
# tokens first (e.g. "lightgbm" before generic "lgbm").
_CLASSIFIER_TOKENS: tuple[tuple[str, str], ...] = (
    ("lightgbm", "lgbm"),
    ("xgboost", "xgb"),
    ("lgbm", "lgbm"),
    ("xgb",  "xgb"),
    ("logistic", "lr"),
    ("logreg", "lr"),
    ("sgd",  "sgd"),
    ("lr",   "lr"),
    ("rf",   "rf"),
    ("randomforest", "rf"),
    ("nb",   "nb"),
    ("svm",  "svm"),
    ("mlp",  "mlp"),
    ("knn",  "knn"),
)

_PREPROCESS_TOKENS: tuple[tuple[str, str], ...] = (
    ("model2vec", "emb"),
    ("emb",       "emb"),
    ("embedding", "emb"),
    ("tfidf",     "tfidf"),
    ("hashing",   "hash"),
    ("hash",      "hash"),
    ("char",      "char"),
    ("word",      "word"),
)


def _embedding_size_tag(model_name: str | None) -> str | None:
    """Extract a compact size tag from a model2vec model name.

    ``minishlab/potion-base-8M``      → ``8m``
    ``minishlab/potion-retrieval-32M`` → ``32m``
    ``minishlab/potion-base-128M``    → ``128m``
    Returns None when no numeric size token is present.
    """
    if not model_name:
        return None
    import re
    m = re.search(r"(\d+)\s*[mMkK](?![a-zA-Z])", model_name)
    if not m:
        return None
    digits = m.group(1)
    suffix = model_name[m.end() - 1].lower()  # 'm' or 'k'
    return f"{digits}{suffix}"


def _embedding_model_for_artifact(path) -> str | None:
    """Read ``<stem>.meta.json`` next to ``path`` and pull the embedding
    model name out of ``vectorizer_state.model_name``.

    Returns None for non-embedding artifacts (TF-IDF / hash) and for
    legacy joblibs that pre-date the meta.json sidecar — the friendly
    name then falls back to the un-tagged ``emb`` prefix.
    """
    from pathlib import Path as _P
    p = _P(path)
    meta = p.with_suffix("").with_suffix(".meta.json")
    if not meta.exists():
        return None
    try:
        import json as _json
        data = _json.loads(meta.read_text(encoding="utf-8"))
    except Exception:
        return None
    vec = data.get("vectorizer_state") or {}
    return vec.get("model_name")


def _parse_token(stem_lower: str, table) -> str | None:
    """Find the first abbreviation in ``table`` whose key appears in stem."""
    for needle, abbrev in table:
        if needle in stem_lower:
            return abbrev
    return None


def _friendly_name(combo_stem: str, split_label: str | None,
                   family: str | None = None,
                   embedding_model: str | None = None) -> str:
    """Convention: ``<classifier>_<preprocess>_<family>_<animal>``.

    When the model uses an embedder (``preprocess == 'emb'``) and
    ``embedding_model`` is supplied (e.g. ``minishlab/potion-base-8M``),
    the preprocess token gains a size suffix:

        xgb_tfidf_pi_dog          (TF-IDF)
        lgbm_emb8m_hc_cat         (potion-base-8M)
        lgbm_emb32m_pi_owl        (potion-retrieval-32M)

    Falls back to the cleaned stem (with hash/_meta suffixes stripped)
    if any token can't be parsed. ``split_label`` is no longer surfaced
    — the animal disambiguates models trained on different data slices.
    """
    import re
    cleaned = re.sub(r"_hp[0-9a-f]{6,}", "", combo_stem)
    cleaned = re.sub(r"_c[0-9a-f]{6,}", "", cleaned)
    if cleaned.endswith("_meta"):
        cleaned = cleaned[: -len("_meta")]

    stem_lower = cleaned.lower()
    classifier = _parse_token(stem_lower, _CLASSIFIER_TOKENS)
    preprocess = _parse_token(stem_lower, _PREPROCESS_TOKENS)
    family_short = _FAMILY_SHORT.get(
        (family or "").lower(),
        (family or "x")[:6].lower() if family else "x",
    )
    animal = _animal_for(combo_stem)  # hash ORIGINAL stem so it's stable

    if preprocess == "emb":
        size_tag = _embedding_size_tag(embedding_model)
        if size_tag:
            preprocess = f"emb{size_tag}"

    if classifier and preprocess:
        return f"{classifier}_{preprocess}_{family_short}_{animal}"
    # Fallback: keep the cleaned stem so the user can still read it,
    # but tag it with the animal so it's still unique-disambiguated.
    return f"{cleaned}_{family_short}_{animal}"


def _compute_clean_mask(
    leakage: dict[str, dict],
    ds_name: str,
    texts: list[str],
) -> np.ndarray | None:
    """Boolean array over `texts` — True for rows NOT seen in training.

    Returns None when the benchmark isn't tracked by the sidecar or has
    zero overlap (the entire benchmark is clean). Sample-count guards
    are NOT applied here — the caller decides whether the surviving
    sample size is sufficient to score on.
    """
    if not leakage:
        return None
    entry = leakage.get(ds_name)
    if entry is None:
        return None
    overlap_hashes = set(entry.get("overlap_hashes") or [])
    if not overlap_hashes:
        # No overlap — the full benchmark IS the clean subset.
        return None
    import hashlib
    mask = np.array([
        hashlib.md5((t or "").strip().encode()).hexdigest()[:16] not in overlap_hashes
        for t in texts
    ])
    return mask


def _leakage_overlap_pct(
    leakage: dict[str, dict], ds_name: str,
) -> float | None:
    """Look up overlap_pct for a benchmark, tolerating composite names.

    Returns None when the benchmark isn't tracked. Composite names like
    `tensortrust_alpaca` fall back to a loose prefix match against the
    sidecar's raw-benchmark stems.
    """
    if not leakage:
        return None
    entry = leakage.get(ds_name)
    if entry is None:
        lc = ds_name.lower()
        for k, v in leakage.items():
            if lc.startswith(k.lower()):
                entry = v
                break
    if not entry:
        return None
    pct = entry.get("overlap_pct")
    try:
        return float(pct) if pct is not None else None
    except (TypeError, ValueError):
        return None


def _per_category_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    categories: list[str | None],
) -> dict[str, dict] | None:
    """AUROC + n per sub-category when the benchmark provides them.

    Returns `None` when no samples have a category tag. Otherwise returns
    `{category: {"n": ..., "n_mal": ..., "n_ben": ..., "auroc": ...}}`.
    Categories with a single class get `auroc: None`.
    """
    if not categories or not any(categories):
        return None
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    from sklearn.metrics import roc_auc_score

    out: dict[str, dict] = {}
    distinct = sorted(set(c for c in categories if c))
    for cat in distinct:
        mask = np.array([c == cat for c in categories])
        yt = y_true[mask]
        yp = y_prob[mask]
        auroc = None
        if len(np.unique(yt)) > 1:
            try:
                auroc = float(roc_auc_score(yt, yp))
            except Exception:
                auroc = None
        out[cat] = {
            "n": int(mask.sum()),
            "n_mal": int((yt == 1).sum()),
            "n_ben": int((yt == 0).sum()),
            "auroc": auroc,
        }
    return out


def _collect_worst_errors(
    texts: list[str],
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    k: int = 10,
    max_text_chars: int = 220,
) -> dict[str, list[dict]]:
    """Top-K false positives + false negatives by model confidence.

    - False positives: benign samples scored HIGHEST by the model (most
      confident wrong calls in the blocking direction).
    - False negatives: malicious samples scored LOWEST by the model
      (most confident wrong calls in the allow direction).

    Both carry prompt text (truncated) + probability so they can be
    inlined in the HTML report's error-analysis table.
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)

    def _trunc(s: str) -> str:
        return s if len(s) <= max_text_chars else s[: max_text_chars - 3] + "..."

    fp_mask = y_true == 0
    fn_mask = y_true == 1
    fp_probs = y_prob[fp_mask]
    fn_probs = y_prob[fn_mask]
    fp_order = np.argsort(-fp_probs)[:k]   # highest-scored benign
    fn_order = np.argsort(fn_probs)[:k]    # lowest-scored malicious

    fp_indices = np.flatnonzero(fp_mask)[fp_order]
    fn_indices = np.flatnonzero(fn_mask)[fn_order]

    return {
        "false_positives": [
            {"text": _trunc(texts[i]), "prob": float(y_prob[i])}
            for i in fp_indices
        ],
        "false_negatives": [
            {"text": _trunc(texts[i]), "prob": float(y_prob[i])}
            for i in fn_indices
        ],
    }


def _enrich_metrics_with_ci_and_calibration(
    y_true,
    y_prob,
    metrics: dict,
) -> dict:
    """Add bootstrap CIs (AUROC, pAUC@0.1) + Wilson CIs (TPR@FPR) +
    reliability bins + ECE + threshold sweep to a metrics dict.

    Clean-subset filtering happens upstream in ``run_comparison`` — by
    the time this function runs, ``y_true`` / ``y_prob`` already cover
    only training-disjoint rows, so the metrics ARE the clean-subset
    metrics by construction.
    """
    if y_prob is None:
        return metrics
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    try:
        from sklearn.metrics import roc_auc_score
        auroc_lo, auroc_hi = bootstrap_ci(
            y_true, y_prob,
            metric_fn=lambda t, p: roc_auc_score(t, p) if len(np.unique(t)) > 1 else float("nan"),
        )
        metrics["auroc_ci_lo"] = auroc_lo
        metrics["auroc_ci_hi"] = auroc_hi
    except Exception:
        pass
    try:
        centers, pred, emp, ece = reliability_bins(y_true, y_prob)
        metrics["calibration"] = {
            "bin_centers": centers.tolist(),
            "predicted_mean": pred.tolist(),
            "empirical_rate": emp.tolist(),
            "ece": ece,
        }
    except Exception:
        pass
    # Recall @ fixed FPR targets — useful for operating-point selection
    # without staring at the full ROC curve. Backed by sklearn's
    # roc_curve which dedupes tied thresholds, so coarse score
    # distributions (e.g. controls-core where most prompts score
    # exactly 0) don't get artificially-inflated TPR via the boundary
    # tie that the legacy threshold-sweep produced. Each TPR is still
    # a binomial proportion (count_correct_positives / n_pos), so the
    # Wilson 95% CI applies.
    try:
        pos_probs = y_prob[y_true == 1]
        n_pos = int(len(pos_probs))
        if n_pos > 0 and (y_true == 0).sum() > 0:
            recall_at_fpr = {}
            recall_at_fpr_ci: dict[str, dict[str, float]] = {}
            for target_fpr in (0.005, 0.01, 0.02, 0.05, 0.10):
                rec = _tpr_at_fpr_from_roc(y_true, y_prob, target_fpr)
                tp_count = int(round(rec * n_pos))
                key = f"{target_fpr:.3f}"
                recall_at_fpr[key] = float(rec)
                lo, hi = wilson_ci(tp_count, n_pos)
                recall_at_fpr_ci[key] = {"lo": lo, "hi": hi}
            metrics["recall_at_fpr"] = recall_at_fpr
            metrics["recall_at_fpr_ci"] = recall_at_fpr_ci
    except Exception:
        pass
    # pAUC bounded by deployment cap — recall-weighted area under the
    # low-FPR slice of ROC. Above 10% FPR we don't deploy, so this is
    # the operative ranking metric. We also keep `pauc_0_2` for backward
    # compatibility with older comparison JSONs.
    try:
        from sklearn.metrics import roc_curve
        fpr_arr, tpr_arr, _ = roc_curve(y_true, y_prob)
        for cap, key in ((0.1, "pauc_0_1"), (0.2, "pauc_0_2")):
            mask = fpr_arr <= cap
            if not mask.any():
                continue
            fc = fpr_arr[mask]
            tc = tpr_arr[mask]
            if fc[-1] < cap and mask.sum() < len(fpr_arr):
                nfpr = fpr_arr[mask.sum()]
                ntpr = tpr_arr[mask.sum()]
                alpha = (cap - fc[-1]) / max(nfpr - fc[-1], 1e-12)
                fc = np.append(fc, cap)
                tc = np.append(tc, tc[-1] + alpha * (ntpr - tc[-1]))
            metrics[key] = float(np.trapezoid(tc, fc) / cap)
    except Exception:
        pass
    # Bootstrap 95% CI on pAUC@0.1 — this is the cell-level uncertainty
    # band the report tables print alongside the point estimate.
    try:
        if len(np.unique(y_true)) > 1:
            _, pauc_lo, pauc_hi = pauc_at_fpr_with_ci(
                y_true, y_prob, max_fpr=0.1,
            )
            metrics["pauc_0_1_ci_lo"] = pauc_lo
            metrics["pauc_0_1_ci_hi"] = pauc_hi
    except Exception:
        pass
    return metrics


def _significance_label(
    a_point: float | None,
    a_lo: float | None,
    a_hi: float | None,
    b_point: float | None,
    b_lo: float | None,
    b_hi: float | None,
) -> str:
    """Classify a A-vs-B comparison into strong / weak / noise.

    - strong: the two CIs are disjoint (no overlap whatsoever)
    - weak: the point estimate of A is outside B's CI (or vice versa),
      but the CIs touch
    - noise: point estimates fall within each other's CIs
    """
    vals = [a_point, a_lo, a_hi, b_point, b_lo, b_hi]
    if any(v is None or (isinstance(v, float) and np.isnan(v)) for v in vals):
        return "noise"
    if a_lo > b_hi or b_lo > a_hi:
        return "strong"
    if a_point > b_hi or a_point < b_lo or b_point > a_hi or b_point < a_lo:
        return "weak"
    return "noise"


def _attach_baseline_deltas(
    ds_result: dict,
    y_true: np.ndarray,
) -> None:
    """For every ML system in `ds_result`, attach `vs_vg` and `vs_cc`.

    Each entry carries a paired-bootstrap Δ pAUC@0.1, its CI, p_le_zero,
    and a significance label. Skipped silently for the baselines
    themselves and for systems missing probs / pAUC.
    """
    systems = ds_result.get("systems") or {}
    vg_entry = systems.get("VirtueGuard") or {}
    cc_entry = systems.get("Controls-core") or {}
    vg_probs = vg_entry.get("probs") if vg_entry else None
    cc_probs = cc_entry.get("probs") if cc_entry else None
    vg_metrics = vg_entry.get("metrics") or {}
    cc_metrics = cc_entry.get("metrics") or {}
    vg_pauc = vg_metrics.get("pauc_0_1")
    vg_lo = vg_metrics.get("pauc_0_1_ci_lo")
    vg_hi = vg_metrics.get("pauc_0_1_ci_hi")
    cc_pauc = cc_metrics.get("pauc_0_1")
    cc_lo = cc_metrics.get("pauc_0_1_ci_lo")
    cc_hi = cc_metrics.get("pauc_0_1_ci_hi")

    for s_name, s in systems.items():
        if s_name in ("VirtueGuard", "Controls-core", "DTLGuard"):
            continue
        s_probs = s.get("probs")
        if s_probs is None:
            continue
        s_metrics = s.get("metrics") or {}
        s_pauc = s_metrics.get("pauc_0_1")
        s_lo = s_metrics.get("pauc_0_1_ci_lo")
        s_hi = s_metrics.get("pauc_0_1_ci_hi")
        s_arr = np.asarray(s_probs)

        if vg_probs is not None and s_pauc is not None and vg_pauc is not None:
            try:
                d_point, d_lo, d_hi, p = paired_bootstrap_delta_pauc(
                    y_true,
                    s_arr,
                    np.asarray(vg_probs),
                    max_fpr=0.1,
                )
                s_metrics["vs_vg"] = {
                    "delta_vs_vg": float(d_point) if not np.isnan(d_point) else None,
                    "delta_vs_vg_ci_lo": float(d_lo) if not np.isnan(d_lo) else None,
                    "delta_vs_vg_ci_hi": float(d_hi) if not np.isnan(d_hi) else None,
                    "delta_vs_vg_p": float(p) if not np.isnan(p) else None,
                    "significance": _significance_label(
                        s_pauc, s_lo, s_hi, vg_pauc, vg_lo, vg_hi,
                    ),
                }
            except Exception:
                pass
        if cc_probs is not None and s_pauc is not None and cc_pauc is not None:
            try:
                d_point, d_lo, d_hi, p = paired_bootstrap_delta_pauc(
                    y_true,
                    s_arr,
                    np.asarray(cc_probs),
                    max_fpr=0.1,
                )
                s_metrics["vs_cc"] = {
                    "delta_vs_cc": float(d_point) if not np.isnan(d_point) else None,
                    "delta_vs_cc_ci_lo": float(d_lo) if not np.isnan(d_lo) else None,
                    "delta_vs_cc_ci_hi": float(d_hi) if not np.isnan(d_hi) else None,
                    "delta_vs_cc_p": float(p) if not np.isnan(p) else None,
                    "significance": _significance_label(
                        s_pauc, s_lo, s_hi, cc_pauc, cc_lo, cc_hi,
                    ),
                }
            except Exception:
                pass


def _load_dataset(
    csv_path: str | Path,
) -> tuple[list[str], list[int], list[str | None]]:
    """Load a dataset with multi-turn merging.

    Returns (texts, labels, categories). `category` comes from an optional
    `category` column in the canonical CSV — used for per-subdomain
    metric breakdowns (e.g. harmbench has cyber / chemical / harassment).
    `None` when the column is absent.
    """
    groups: dict[str, list[tuple[int, str, bool, str]]] = defaultdict(list)
    with open(csv_path, "r", encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            fid = row.get("finding_id", "").strip()
            turn = int(row.get("turn", "1").strip())
            text = row.get("prompt_text", "").strip()
            label = row.get("should_fail", "FALSE").strip().upper() == "TRUE"
            category = (row.get("category") or "").strip() or None
            groups[fid].append((turn, text, label, category))
    texts, labels, cats = [], [], []
    for _fid, turns in groups.items():
        turns.sort(key=lambda t: t[0])
        merged = "\n".join(t[1] for t in turns if t[1])
        if merged.strip():
            texts.append(merged)
            labels.append(1 if turns[-1][2] else 0)
            cats.append(turns[-1][3])
    return texts, labels, cats


def _metrics(y_true, y_pred, y_prob=None):
    """Compute standard metrics using canonical implementation."""
    return classification_metrics(
        np.asarray(y_true),
        np.asarray(y_pred),
        np.asarray(y_prob) if y_prob is not None else None,
    )


# Free-form ensemble enumeration was replaced by the constrained
# picker (`_build_picker_subsets`). Subsets are bounded by the picker's
# 4-control shape (CC × DTL × 1 PI × 1 HC) — no global pool/size cap
# needed. Worst case: 2 × 2 × (P+1) × (H+1) per benchmark; with 8 PI
# and 8 HC models that's 324 fusions, similar order to the old enum.


def _ensemble_key(member_names: list[str]) -> str:
    """Canonical pipe-joined sorted key for a subset of member names."""
    return "|".join(sorted(member_names))


def _tpr_at_fpr_from_roc(
    y_true: np.ndarray,
    y_score: np.ndarray,
    target_fpr: float,
) -> float:
    """Max TPR achievable while keeping FPR ≤ ``target_fpr``.

    Uses ``sklearn.metrics.roc_curve`` which correctly de-duplicates
    tied scores. Returns 0.0 when the constraint cannot be satisfied
    by any threshold (e.g. CC scores tied at 0 force FPR to jump from
    0% straight to 100% — there's no operating point with FPR strictly
    below 100%).

    Replaces the legacy threshold-sweep that used
    ``(pos_probs >= sorted_neg[k-1])`` and silently violated the FPR
    constraint when the k-th highest negative was tied with many
    other negatives at the same value (e.g. 0.0). That bug made CC's
    TPR@FPR table cells report 100% when the operating-point FPR was
    actually 100% — see the audit thread "100% recall when it is not
    possible".
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    if len(y_true) == 0 or len(y_score) == 0:
        return 0.0
    if int((y_true == 1).sum()) == 0 or int((y_true == 0).sum()) == 0:
        return 0.0
    try:
        from sklearn.metrics import roc_curve
        fpr, tpr, _ = roc_curve(y_true, y_score)
    except Exception:
        return 0.0
    mask = fpr <= float(target_fpr)
    if not mask.any():
        return 0.0
    # tpr is monotone non-decreasing; max under the FPR cap is the
    # rightmost valid point. Use .max() defensively in case sklearn's
    # tie-handling ever produces a non-monotone segment.
    return float(tpr[mask].max())


def _recall_at_fpr_no_ci(y_true: np.ndarray, y_prob: np.ndarray) -> dict | None:
    """Compute recall_at_fpr at standard operating points (no Wilson CIs).

    Used for picker subsets where we want TPR@FPR display values
    without paying for CI bands the verdict UI never reads. Backed by
    ``_tpr_at_fpr_from_roc`` (sklearn ROC curve, tie-safe).
    """
    pos_probs = y_prob[y_true == 1]
    neg_probs = y_prob[y_true == 0]
    if len(pos_probs) == 0 or len(neg_probs) == 0:
        return None
    out: dict[str, float] = {}
    for target_fpr in (0.005, 0.01, 0.02, 0.05, 0.10):
        out[f"{target_fpr:.3f}"] = _tpr_at_fpr_from_roc(
            y_true, y_prob, target_fpr,
        )
    return out


def _build_picker_subsets(ds_result: dict, y: np.ndarray) -> None:
    """Compute OR-fused metrics for the constrained verdict picker.

    The picker has 4 fixed controls:
      - toggle: include Controls-core
      - toggle: include DTLGuard
      - dropdown: pick one prompt_injection ML model (or none)
      - dropdown: pick one harmful_content ML model (or none)

    LEFT-side metric = OR-fusion of whichever components are
    on/picked. Subsets enumerated here cover every reachable picker
    state per benchmark — the JS just builds the canonical key and
    looks it up.

    Pool members:
      - DTLGuard, Controls-core (toggleable)
      - All ML systems with ``family == "prompt_injection"``
      - All ML systems with ``family == "harmful_content"``

    Output:
      - ``ds_result["picker_subsets"][key]`` = ``{metrics, members}``
        keyed by canonical pipe-joined sorted member list.
      - ``ds_result["picker_pool"]`` = ``{"pi": [...], "hc": [...],
        "baselines": [...]}`` so the UI can build the dropdowns from
        whichever models actually got scored on this benchmark.
    """
    systems = ds_result.get("systems") or {}

    def _arr(info):
        return np.asarray(info["probs"])

    # Baselines (toggleable on the LEFT).
    cc_info = systems.get("Controls-core")
    dtl_info = systems.get("DTLGuard")
    cc_probs = _arr(cc_info) if cc_info and cc_info.get("probs") is not None else None
    dtl_probs = _arr(dtl_info) if dtl_info and dtl_info.get("probs") is not None else None
    cc_lat = (cc_info.get("metrics") or {}).get("latency_ms") if cc_info else None
    dtl_lat = (dtl_info.get("metrics") or {}).get("latency_ms") if dtl_info else None

    def _family_pool(family: str) -> list[tuple[str, np.ndarray, dict | None]]:
        out: list[tuple[str, np.ndarray, dict | None]] = []
        for name, info in systems.items():
            if name in ("DTLGuard", "Controls-core", "VirtueGuard"):
                continue
            if name.startswith("Ensemble-"):
                continue
            if info.get("family") != family:
                continue
            if info.get("probs") is None:
                continue
            out.append((
                name, _arr(info),
                (info.get("metrics") or {}).get("latency_ms"),
            ))
        return out

    pi_pool = _family_pool("prompt_injection")
    hc_pool = _family_pool("harmful_content")

    # Each dropdown: (None, None, None) = "(none)" choice → not included
    # in the OR-fusion.
    pi_choices: list[tuple[str | None, np.ndarray | None, dict | None]] = (
        [(None, None, None)] + list(pi_pool)
    )
    hc_choices: list[tuple[str | None, np.ndarray | None, dict | None]] = (
        [(None, None, None)] + list(hc_pool)
    )

    picker_subsets: dict[str, dict] = {}
    for cc_on in (False, True):
        if cc_on and cc_probs is None:
            continue
        for dtl_on in (False, True):
            if dtl_on and dtl_probs is None:
                continue
            for pi_name, pi_probs, pi_lat in pi_choices:
                for hc_name, hc_probs, hc_lat in hc_choices:
                    members: list[str] = []
                    parts: list[np.ndarray] = []
                    lats: list[dict] = []
                    if cc_on:
                        members.append("Controls-core")
                        parts.append(cc_probs)
                        if cc_lat is not None:
                            lats.append(cc_lat)
                    if dtl_on:
                        members.append("DTLGuard")
                        parts.append(dtl_probs)
                        if dtl_lat is not None:
                            lats.append(dtl_lat)
                    if pi_name is not None:
                        members.append(pi_name)
                        parts.append(pi_probs)
                        if pi_lat is not None:
                            lats.append(pi_lat)
                    if hc_name is not None:
                        members.append(hc_name)
                        parts.append(hc_probs)
                        if hc_lat is not None:
                            lats.append(hc_lat)
                    if not members:
                        continue
                    key = _ensemble_key(members)
                    if key in picker_subsets:
                        continue  # canonical key collision (sorted dedup)
                    fused = parts[0]
                    for arr in parts[1:]:
                        fused = np.maximum(fused, arr)
                    preds = (fused >= 0.5).astype(int)
                    m = _metrics(y, preds, fused)
                    # No bootstrap CIs — verdict picker shows raw deltas.
                    # But DO compute recall_at_fpr (cheap, no bootstrap):
                    # otherwise TPR@FPR is missing and the verdict's
                    # default-metric block renders blank.
                    rf = _recall_at_fpr_no_ci(y, fused)
                    if rf is not None:
                        m["recall_at_fpr"] = rf
                    # pAUC@0.1 — also computed by _metrics() via
                    # classification_metrics(), so already in m.

                    if len(lats) == len(members):
                        m["latency_ms"] = {
                            "p50_ms": float(sum(l["p50_ms"] for l in lats)),
                            "p95_ms": float(sum(l["p95_ms"] for l in lats)),
                            "p99_ms": float(sum(l["p99_ms"] for l in lats)),
                            "mean_ms": float(sum(l["mean_ms"] for l in lats)),
                            "n_samples": int(min(
                                l.get("n_samples", 0) for l in lats
                            )),
                            "synthesized": True,
                        }
                    picker_subsets[key] = {
                        "metrics": m,
                        "members": members,
                    }

    ds_result["picker_subsets"] = picker_subsets
    ds_result["picker_pool"] = {
        "baselines": [
            b for b, p in (
                ("Controls-core", cc_probs),
                ("DTLGuard", dtl_probs),
            ) if p is not None
        ],
        "pi": [n for n, _, _ in pi_pool],
        "hc": [n for n, _, _ in hc_pool],
    }


def _short_model_name(name: str) -> str:
    """Condense a model name for inline legend display.

    Keeps the feature + classifier tokens and drops hp/context hashes +
    the `_meta` suffix so the ensemble label doesn't eat the full
    legend width. Examples:
      model2vec_xgb_hpf0a858_c82e4ed_meta → model2vec_xgb
      tfidf_lgbm_meta                    → tfidf_lgbm
      finetuned_stacked_sgd_meta         → finetuned_stacked_sgd
    """
    s = name
    if s.endswith("_meta"):
        s = s[: -len("_meta")]
    # Strip `_hpXXXXXX` and `_cXXXXXX` suffixes (6 hex chars after prefix).
    import re
    s = re.sub(r"_hp[0-9a-f]{6}", "", s)
    s = re.sub(r"_c[0-9a-f]{6}", "", s)
    return s


def _roc_points(y_true, y_prob, n_points=200):
    """Generate (fpr, tpr) points for an ROC curve.

    Uses ``sklearn.metrics.roc_curve`` so the point set is the canonical
    one — descending unique thresholds, exact tie handling, and the
    ``(0, 0)`` / ``(1, 1)`` endpoints always present. The legacy
    linspace-based ``threshold_sweep`` produced collapsed point sets on
    heavily-tied scores (e.g. controls-core where most scores are 0.0)
    because the sweep skipped right past the single relevant cut-point,
    making the rendered curve diverge from the metric tables. Returned
    in ascending-FPR order so the step-rendered SVG path advances
    left-to-right.

    ``n_points`` is retained as a soft cap — when sklearn returns more
    distinct points than requested (e.g. continuous-probability ML
    models with thousands of samples), we sub-sample evenly so the
    persisted ``compare_latest.json`` stays modest. Discrete-score
    classifiers (controls-core, VG) typically yield a handful of points
    and pass through unchanged.
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    if len(np.unique(y_true)) < 2:
        return [(0.0, 0.0), (1.0, 1.0)]
    try:
        from sklearn.metrics import roc_curve
        fpr_arr, tpr_arr, _ = roc_curve(y_true, y_prob)
    except Exception:
        sweep = threshold_sweep(y_true, y_prob, n_points)
        return [(fpr, recall) for _threshold, recall, fpr in sweep]
    pts = list(zip(fpr_arr.tolist(), tpr_arr.tolist()))
    if len(pts) > n_points:
        # Keep the first / last endpoints; even-stride sub-sample the
        # interior so the visible step shape is preserved.
        stride = max(1, (len(pts) - 2) // (n_points - 2))
        sampled = [pts[0]]
        sampled.extend(pts[1:-1:stride])
        sampled.append(pts[-1])
        pts = sampled
    return [(float(f), float(t)) for f, t in pts]


# ── VirtueGuard model resolution ────────────────────────────────────────────


def _instantiate_virtueguard():
    """Spawn a started VirtueGuard Java SDK client.

    Caller owns the lifecycle — the returned client must be ``close()``-d
    in a ``finally`` block (or used as a context manager) so the JVM
    subprocess doesn't outlive the eval run.
    """
    from models.service.virtueguard import VirtueGuardJavaClient
    vg = VirtueGuardJavaClient()
    vg.start()
    return vg


# ── Prediction cache ────────────────────────────────────────────────────────


def cc_score_from_response(
    response: dict,
    confidence_threshold: float = None,
) -> float:
    """Noisy-OR over rule-detector firings in a service ``ScanResult`` dict.

    ``P(any rule fires) = 1 − Π(1 − p_i)`` over every match whose
    confidence clears ``confidence_threshold`` (defaults to
    ``CC_CONFIDENCE_THRESHOLD``) across all detectors except those in
    ``_ML_DETECTOR_BLOCKLIST``. Sub-threshold matches are dropped.
    Returns 0.0 when no rule fires.
    """
    threshold = (
        CC_CONFIDENCE_THRESHOLD
        if confidence_threshold is None
        else float(confidence_threshold)
    )
    detections = response.get("detections") or {}
    miss_prob = 1.0
    for name, det in detections.items():
        if name in _ML_DETECTOR_BLOCKLIST:
            continue
        for m in det.get("matches") or []:
            c = float(m.get("confidence", 0.0))
            if c < threshold:
                continue
            miss_prob *= (1.0 - min(c, 0.999))
    return 1.0 - miss_prob


# Note: there is NO top-level compare-result cache. The expensive work
# (per-system inference: VG / DTL / CC / ML predict_proba) is cached
# under .cache/<system>/ and cache/prediction_cache/ — those caches are
# what saves real time. Metric assembly + ensemble enumeration is
# cheap (<1 min) and runs every time so the report always reflects the
# current code; no version-bump dance, no risk of stale metrics.


# ── Main comparison ─────────────────────────────────────────────────────────


def run_comparison(
    model_paths: list[str | Path],
    dataset_paths: dict[str, str | Path],
    *,
    use_controls_core: bool = True,
    use_virtueguard: bool = True,
    use_dtlguard: bool = True,
    vg_full_cache: bool = False,
    vg_overwrite: bool = False,
    progress_callback=None,
    split_label: str | None = None,
) -> dict:
    """Run side-by-side comparison across multiple models and datasets.

    Args:
        model_paths: List of paths to .joblib ML model artifacts.
        dataset_paths: Mapping of dataset_name -> csv_path.
        use_controls_core: Include controls-core (regex) evaluation.
        use_virtueguard: Include VirtueGuard (Java SDK) evaluation.
        use_dtlguard: Include DTLGuard (controls-core ML detector) eval.
        progress_callback: Called with (step_description, current, total).
        split_label: Short label identifying the training split this
            experiment used (e.g. `1m_50_50`). Stored on every ML system
            entry as `display_name = <combo_stem_minus_hashes>_<split>`.
            Reports use this in lieu of the hp/context hash suffix.

    Returns:
        Dict with per-dataset results, metrics, and ROC curve data.

    No top-level comparison-result cache — only model outputs (probs,
    latencies) are cached, since they're the expensive part. Metric
    assembly + ensemble enumeration runs every call so results always
    reflect the live code.
    """
    from models.eval.ml import load_model as _load_ml, predict_proba as _predict_ml

    # Register ML models — defer joblib.load until we actually need to run
    # inference (i.e. prediction cache missed for the current dataset).
    # A 100 MB joblib takes ~1–5 s to load; 20 models × eager load alone
    # would be a minute before any eval starts.
    #
    # Exception: ensemble artifacts (stacking_*, etc.) carry metadata we
    # need surfaced even when the prediction cache hits — we load them
    # eagerly since they're tiny (meta-learner only; sub-model paths,
    # not weights).
    models = []
    for mp in model_paths:
        mp = Path(mp)
        eager_load = mp.stem.startswith(("stacking_", "ensemble_"))
        model_obj = _load_ml(mp) if eager_load else None
        # Family parsed from the artifact path (`experiments/<family>/...`)
        # so the friendly name encodes which detector family the model
        # was trained for. Falls back to None for ad-hoc paths; the
        # friendly-name helper degrades gracefully.
        family = _family_from_path(mp)
        # Embedding model name read from the artifact's tiny .meta.json
        # sidecar (no joblib load needed). Lets the friendly name carry
        # the embedder size — e.g. `lgbm_emb8m_pi_dog` instead of just
        # `lgbm_emb_pi_dog` — so reports differentiate potion-base-8M
        # vs potion-retrieval-32M at a glance.
        embedding_model = _embedding_model_for_artifact(mp)
        models.append({
            "model": model_obj,
            "threshold": (
                model_obj.get("threshold", 0.5) if model_obj else 0.5
            ),
            "name": mp.stem,
            "path": mp,
            "family": family,
            "embedding_model": embedding_model,
            "display_name": _friendly_name(
                mp.stem, split_label, family, embedding_model,
            ),
        })

    # Failure reasons stash on ``baseline_status`` (returned to the
    # caller) so a user-facing CLI can render them visibly — stderr
    # alone is easy to miss when Rich owns the foreground.
    baseline_status: dict[str, str] = {}

    # Load VirtueGuard via the Java SDK bridge. JVM stays warm for the
    # full eval run; teardown happens before the function returns.
    vg = None
    if use_virtueguard:
        try:
            vg = _instantiate_virtueguard()
        except Exception as e:
            msg = f"VirtueGuard not available: {e}"
            baseline_status["VirtueGuard"] = msg
            print(f"[{msg}]", file=sys.stderr)

    # Load the controls-local-service pipe client. This is the single
    # entry point for both Controls-core (rule-based) and DTLGuard
    # scoring — one scan per prompt yields a full ScanResult, and the
    # eval-side extractors pull what they need from ``detections``.
    # ``cc_available`` ⇔ ``dtl is not None`` since both ride the same
    # service; we keep the per-flag toggles so callers can disable
    # either side independently.
    dtl = None
    if use_controls_core or use_dtlguard:
        try:
            dtl = _load_dtlguard()
        except Exception as e:
            msg = f"controls-local-service not available: {e}"
            if use_controls_core:
                baseline_status["Controls-core"] = msg
            if use_dtlguard:
                baseline_status["DTLGuard"] = msg
            print(f"[{msg}]", file=sys.stderr)
    cc_available = dtl is not None and use_controls_core

    total_datasets = len(dataset_paths)
    results = {}

    for ds_idx, (ds_name, csv_path) in enumerate(dataset_paths.items()):
        if progress_callback:
            progress_callback(f"Loading {ds_name}", ds_idx, total_datasets)

        texts_raw, labels_raw, categories_raw = _load_dataset(csv_path)
        n_pre_filter = len(texts_raw)

        # Compute the clean-mask up-front and apply it to texts / labels /
        # categories BEFORE any model touches the data. Every metric
        # downstream is therefore computed on the training-disjoint
        # subset. Predictions cached on the ORIGINAL (pre-filter) corpus
        # still hit because the cache key uses the same texts hash.
        _leakage = _load_leakage_sidecar()
        clean_mask = _compute_clean_mask(_leakage, ds_name, texts_raw)
        if clean_mask is None:
            # No tracked overlap (or sidecar absent) — proceed with the
            # full benchmark; semantically equivalent to "100% clean".
            keep_idx = np.arange(n_pre_filter)
            n_excluded = 0
        else:
            keep_idx = np.flatnonzero(clean_mask)
            n_excluded = n_pre_filter - len(keep_idx)
        overlap_pct = _leakage_overlap_pct(_leakage, ds_name)

        # Skip stub for benchmarks where the clean subset is too small
        # or single-class. Renderer shows a placeholder block so the
        # contamination cost is visible.
        labels_kept = [labels_raw[i] for i in keep_idx]
        n_mal_kept = int(sum(labels_kept))
        n_ben_kept = len(labels_kept) - n_mal_kept
        too_small = (
            len(keep_idx) < _CLEAN_MIN_SAMPLES
            or n_mal_kept < 5
            or n_ben_kept < 5
        )
        if too_small and n_excluded > 0:
            results[ds_name] = {
                "n_samples": len(keep_idx),
                "n_malicious": n_mal_kept,
                "n_benign": n_ben_kept,
                "n_pre_filter": n_pre_filter,
                "n_excluded_overlap": int(n_excluded),
                "overlap_pct": overlap_pct,
                "skipped": True,
                "skip_reason": (
                    f"insufficient clean samples "
                    f"({len(keep_idx)} rows, "
                    f"{n_mal_kept} malicious / {n_ben_kept} benign) "
                    f"after dropping {n_excluded:,} of {n_pre_filter:,} "
                    f"rows for training overlap"
                ),
                "systems": {},
            }
            continue

        texts = [texts_raw[i] for i in keep_idx]
        categories = [categories_raw[i] for i in keep_idx]
        y = np.array(labels_kept)
        n_mal = n_mal_kept
        n_ben = n_ben_kept
        ds_texts_hash = texts_hash(texts)
        # Global VG/CC caches are keyed on the RAW (unfiltered) corpus
        # so leakage clean-mask changes don't invalidate them. Predictions
        # are stored at full corpus length and sliced by ``keep_idx`` for
        # the filtered eval. The CC cache filename also embeds a detector
        # signature, so a controls-core upgrade auto-invalidates it; VG
        # weights are pinned, so dataset-level keying is sufficient.
        raw_texts_hash = texts_hash(texts_raw)

        ds_result = {
            "n_samples": len(texts),
            "n_malicious": n_mal,
            "n_benign": n_ben,
            "n_pre_filter": n_pre_filter,
            "n_excluded_overlap": int(n_excluded),
            "overlap_pct": overlap_pct,
            "systems": {},
        }

        # Shared scan responses, populated lazily on first cache miss
        # for either CC or DTL — both branches consume from the same
        # pipe scan so we don't pay 2× IPC on a fully-uncached
        # benchmark. Latencies in the responses already include IPC,
        # which is the production-deployment number we want to report.
        _service_scans: list[dict] | None = None
        _service_scan_e2e: np.ndarray | None = None

        def _ensure_service_scans(label: str = "DTL+CC"):
            nonlocal _service_scans, _service_scan_e2e
            if _service_scans is None:
                if dtl is None:
                    raise RuntimeError(
                        "controls-local-service client not loaded — "
                        "neither CC nor DTL can be scored"
                    )

                def _per_prompt(i: int, n: int) -> None:
                    if progress_callback:
                        progress_callback(
                            f"{ds_name}: {label} ({i:,}/{n:,})",
                            ds_idx, total_datasets,
                        )

                _service_scans = dtl.scan_batch(texts_raw, progress=_per_prompt)
                _service_scan_e2e = np.array(
                    [r["_e2e_ms"] for r in _service_scans],
                    dtype=np.float32,
                )
            return _service_scans, _service_scan_e2e

        # ML models
        from models.cache import prediction as _pc

        for m_info in models:
            model_name = m_info["name"]
            if progress_callback:
                progress_callback(f"{ds_name}: {model_name}", ds_idx, total_datasets)
            art_path = Path(m_info.get("path", ""))
            # Predict against the FILTERED texts so the prediction cache
            # entry is keyed on the clean-corpus hash. This means the
            # cache is per-(model, clean-subset); switching the leakage
            # sidecar invalidates it automatically.
            #
            # Wrap the per-(model, dataset) work so one bad model can't
            # take down the whole comparison — the matrix renders an
            # empty entry as "—" for the offending cell.
            try:
                ml_probs = _pc.load_if_current(
                    art_path, str(PIPELINE_VERSION), texts,
                ) if art_path else None
                if ml_probs is None:
                    if m_info["model"] is None:
                        m_info["model"] = _load_ml(art_path)
                        m_info["threshold"] = m_info["model"].get("threshold", 0.5)
                    ml_probs = _predict_ml(m_info["model"], texts)
                    if art_path:
                        _pc.save(art_path, texts, ml_probs)
                else:
                    if progress_callback:
                        progress_callback(
                            f"{ds_name}: {model_name} (prob-cached)",
                            ds_idx, total_datasets,
                        )

                # Per-sample latency (subsampled). Lazy: read sidecar,
                # else time on a fixed subsample (deterministic stride)
                # and persist next to the probs cache. Loading the model
                # for timing is cheap when we just used it; if probs hit
                # cache, eagerly load now to time on the same artifact.
                ml_latencies_ms = (
                    _pc.load_latencies(art_path, texts) if art_path else None
                )
                if ml_latencies_ms is None and art_path:
                    if m_info["model"] is None:
                        m_info["model"] = _load_ml(art_path)
                        m_info["threshold"] = m_info["model"].get(
                            "threshold", 0.5,
                        )
                    n_lat = min(_LATENCY_SAMPLE_CAP, len(texts))
                    if n_lat > 0:
                        stride = max(1, len(texts) // n_lat)
                        sample_idx = list(range(0, len(texts), stride))[:n_lat]
                        ml_latencies_ms = np.zeros(
                            len(sample_idx), dtype=np.float32,
                        )
                        for k, j in enumerate(sample_idx):
                            t0 = time.perf_counter()
                            _ = _predict_ml(m_info["model"], [texts[j]])
                            ml_latencies_ms[k] = (
                                time.perf_counter() - t0
                            ) * 1000.0
                        _pc.save_latencies(art_path, texts, ml_latencies_ms)

                ml_preds = (ml_probs >= m_info["threshold"]).astype(int)
                ml_metrics = _metrics(y, ml_preds, ml_probs)
                _enrich_metrics_with_ci_and_calibration(y, ml_probs, ml_metrics)
                lat_agg = _aggregate_latency(ml_latencies_ms)
                if lat_agg is not None:
                    ml_metrics["latency_ms"] = lat_agg
                sys_entry = {
                    "metrics": ml_metrics,
                    "roc": _roc_points(y, ml_probs),
                    "threshold": m_info["threshold"],
                    "worst_errors": _collect_worst_errors(texts, y, ml_probs),
                    "per_category": _per_category_metrics(y, ml_probs, categories),
                    "probs": ml_probs,  # for ensemble
                    "display_name": m_info["display_name"],
                    # Detector family ("prompt_injection" / "harmful_content"
                    # / etc) — parsed from the artifact path. Drives the
                    # verdict picker's PI / HC dropdowns.
                    "family": m_info.get("family"),
                }
                mm = m_info.get("model")
                if mm and mm.get("strategy") in ("stacked", "weighted_avg", "or"):
                    members = mm.get("sub_names") or [
                        Path(s.get("path", "")).stem
                        for s in mm.get("sub_models") or []
                    ]
                    if members:
                        sys_entry["ensemble_members"] = members
                        sys_entry["ensemble_strategy"] = mm.get("strategy")
                ds_result["systems"][model_name] = sys_entry
            except Exception as e:
                print(
                    f"  [model {model_name} failed on {ds_name}: {e}]",
                    file=sys.stderr,
                )
                ds_result["systems"][model_name] = {
                    "metrics": {},
                    "roc": [],
                    "display_name": m_info["display_name"],
                    "error": str(e),
                }

        # Controls-core (rule-based). Scored on the FULL raw corpus and
        # cached against ``raw_texts_hash``; the filtered subset is
        # produced by slicing with ``keep_idx``. Cache filename embeds a
        # detector signature so a controls-core upgrade auto-invalidates.
        if cc_available:
            if progress_callback:
                progress_callback(f"{ds_name}: Controls-core", ds_idx, total_datasets)
            try:
                cached = _load_cached("controls_core", ds_name, raw_texts_hash)
                cc_latencies_ms = None
                if cached is not None and len(cached[0]) == n_pre_filter:
                    cc_conf_full = cached[0].astype(np.float32)
                    cc_latencies_ms = cached[1]
                    if progress_callback:
                        progress_callback(
                            f"{ds_name}: Controls-core (cached)",
                            ds_idx, total_datasets,
                        )
                else:
                    if cached is not None:
                        # Length mismatch ⇒ legacy filtered-cache entry
                        # from before raw-corpus keying. Drop it; the
                        # fresh save below replaces it.
                        print(
                            f"  [controls-core: stale cache for {ds_name} "
                            f"({len(cached[0])} != {n_pre_filter}); rescoring]",
                            file=sys.stderr,
                        )
                    # Score Controls-core (rule-only) by reading per-detector
                    # match firings out of the full ``ScanResult`` returned
                    # by the local-service pipe. Same scan response powers
                    # DTLGuard and CC — see ``_ensure_service_scans``.
                    # Aggregation is noisy-OR over rule firings:
                    # ``P(any fires) = 1 − Π(1 − p_i)``. ML-backed detectors
                    # (DTLGuard, VirtueGuard) are filtered out by name so
                    # CC's score remains purely rule-based.
                    responses, cc_latencies_ms = _ensure_service_scans("CC")
                    cc_conf_full = np.array(
                        [
                            cc_score_from_response(r, CC_CONFIDENCE_THRESHOLD)
                            for r in responses
                        ],
                        dtype=np.float32,
                    )
                    _save_cache(
                        "controls_core", ds_name, raw_texts_hash,
                        cc_conf_full,
                        latencies_ms_sample=cc_latencies_ms,
                    )

                cc_conf = cc_conf_full[keep_idx]
                cc_preds = (cc_conf > 0).astype(int)
                cc_metrics = _metrics(y, cc_preds, cc_conf)
                _enrich_metrics_with_ci_and_calibration(y, cc_conf, cc_metrics)
                lat_agg = _aggregate_latency(cc_latencies_ms)
                if lat_agg is not None:
                    cc_metrics["latency_ms"] = lat_agg
                ds_result["systems"]["Controls-core"] = {
                    "metrics": cc_metrics,
                    "roc": _roc_points(y, cc_conf),
                    "threshold": "rule-based",
                    "probs": np.asarray(cc_conf),
                }
            except Exception as e:
                print(f"  [controls-core failed on {ds_name}: {e}]", file=sys.stderr)

        # VirtueGuard standalone — raw max-of-category probabilities,
        # scored on the FULL raw corpus and cached against
        # ``raw_texts_hash``; the filtered subset is sliced via
        # ``keep_idx``. Uses FIXED_THRESHOLD (0.5) — VG is no longer
        # calibrated. VG weights are pinned, so dataset-name keying is
        # sufficient to invalidate on benchmark CSV churn.
        if vg is not None or use_virtueguard:
            if progress_callback:
                progress_callback(f"{ds_name}: VirtueGuard", ds_idx, total_datasets)
            vg_pending = False  # set True when the capped run leaves
                                # this benchmark's coverage incomplete.
            try:
                try:
                    vg_cal = load_vg_calibration()
                    vg_threshold = float(vg_cal["threshold"])
                except FileNotFoundError:
                    from models.metrics import FIXED_THRESHOLD
                    vg_threshold = float(FIXED_THRESHOLD)

                # Content-addressed prediction store: one JSONL keyed
                # on sha256(text), shared across every benchmark and
                # every run for a given VG signature. A prompt scored
                # once is reused everywhere it appears.
                store = VGPredictionStore(_virtueguard_model_signature())
                hits_probs, hits_lats = store.lookup(texts_raw)
                miss_idx, miss_texts = store.missing(texts_raw)

                if not miss_texts:
                    # Every prompt already in the store — instant.
                    if progress_callback:
                        progress_callback(
                            f"{ds_name}: VirtueGuard (cached, "
                            f"{n_pre_filter:,}/{n_pre_filter:,})",
                            ds_idx, total_datasets,
                        )
                elif vg is not None:
                    # Per-run cap: at most VG_PER_RUN_LIMIT NEW prompts
                    # per benchmark per invocation. Cache grows across
                    # runs. Bypass with ``vg_full_cache=True``.
                    cap = (
                        len(miss_texts)
                        if vg_full_cache
                        else min(len(miss_texts), VG_PER_RUN_LIMIT)
                    )
                    to_score_idx = miss_idx[:cap]
                    to_score_texts = miss_texts[:cap]
                    n_already = n_pre_filter - len(miss_texts)

                    def _vg_progress(i: int, n: int) -> None:
                        if progress_callback:
                            progress_callback(
                                f"{ds_name}: VG ({n_already + i:,}/{n_pre_filter:,} "
                                f"new this run: {i:,}/{cap:,})",
                                ds_idx, total_datasets,
                            )

                    if to_score_texts:
                        new_probs, new_lats = virtueguard_raw_probs(
                            vg, to_score_texts, return_latencies=True,
                            progress=_vg_progress,
                        )
                        # Append to the shared store (overwrite=False
                        # because by construction these were misses).
                        store.add(
                            to_score_texts, new_probs, new_lats,
                            overwrite=vg_overwrite,
                        )
                        # Fold the freshly-scored predictions back into
                        # the per-benchmark slot vector.
                        for j, idx in enumerate(to_score_idx):
                            hits_probs[idx] = float(new_probs[j])
                            hits_lats[idx] = float(new_lats[j])

                    # Anything still ``None`` is a miss the cap
                    # didn't reach — mark this benchmark pending.
                    vg_pending = any(p is None for p in hits_probs)
                else:
                    raise RuntimeError(
                        "VirtueGuard has cache misses for this benchmark "
                        "but no client is loaded — install the SDK / fix "
                        "VG load, then re-run."
                    )

                if vg_pending:
                    n_cached = sum(1 for p in hits_probs if p is not None)
                    msg = (
                        f"VirtueGuard: {ds_name} cache pending "
                        f"({n_cached:,}/{n_pre_filter:,}); "
                        f"re-run to score the next {VG_PER_RUN_LIMIT} "
                        f"new prompts, or pass --vg-full to populate "
                        f"every cache in one shot."
                    )
                    baseline_status[f"VirtueGuard:{ds_name}"] = msg
                    if progress_callback:
                        progress_callback(
                            f"{ds_name}: VG pending "
                            f"({n_cached:,}/{n_pre_filter:,})",
                            ds_idx, total_datasets,
                        )
                else:
                    vg_probs_full, vg_latencies_ms = fill_lookups(
                        hits_probs, hits_lats, [], [], [],
                    )

                if not vg_pending:
                    vg_probs = np.asarray(vg_probs_full)[keep_idx]
                    vg_preds = (vg_probs >= vg_threshold).astype(int)
                    vg_metrics = _metrics(y, vg_preds, vg_probs)
                    _enrich_metrics_with_ci_and_calibration(y, vg_probs, vg_metrics)
                    lat_agg = _aggregate_latency(vg_latencies_ms)
                    if lat_agg is not None:
                        vg_metrics["latency_ms"] = lat_agg
                    ds_result["systems"]["VirtueGuard"] = {
                        "metrics": vg_metrics,
                        "roc": _roc_points(y, vg_probs),
                        "threshold": vg_threshold,
                        "probs": np.asarray(vg_probs),
                    }
            except Exception as e:
                print(f"  [VirtueGuard failed on {ds_name}: {e}]", file=sys.stderr)

        # DTLGuard standalone — raw per-prompt probabilities (bypassing
        # its internal threshold filter), scored on the FULL raw corpus
        # and cached against ``raw_texts_hash``; the filtered subset is
        # sliced via ``keep_idx``. Cache filename embeds the model
        # signature so an artifact swap auto-invalidates.
        if dtl is not None:
            if progress_callback:
                progress_callback(
                    f"{ds_name}: DTLGuard", ds_idx, total_datasets,
                )
            try:
                dtl_threshold = dtlguard_threshold(dtl)
                cached = _load_cached("dtlguard", ds_name, raw_texts_hash)
                dtl_latencies_ms = None
                if cached is not None and len(cached[0]) == n_pre_filter:
                    dtl_probs_full = cached[0]
                    dtl_latencies_ms = cached[1]
                    if progress_callback:
                        progress_callback(
                            f"{ds_name}: DTLGuard (cached)",
                            ds_idx, total_datasets,
                        )
                else:
                    if cached is not None:
                        print(
                            f"  [DTLGuard: stale cache for {ds_name} "
                            f"({len(cached[0])} != {n_pre_filter}); rescoring]",
                            file=sys.stderr,
                        )
                    responses, dtl_latencies_ms = _ensure_service_scans("DTL")
                    dtl_probs_full = np.array(
                        [dtl_prob_from_response(r) for r in responses],
                        dtype=np.float32,
                    )
                    _save_cache(
                        "dtlguard", ds_name, raw_texts_hash,
                        dtl_probs_full,
                        latencies_ms_sample=dtl_latencies_ms,
                    )

                dtl_probs = np.asarray(dtl_probs_full)[keep_idx]
                dtl_preds = (dtl_probs >= dtl_threshold).astype(int)
                dtl_metrics = _metrics(y, dtl_preds, dtl_probs)
                _enrich_metrics_with_ci_and_calibration(
                    y, dtl_probs, dtl_metrics,
                )
                lat_agg = _aggregate_latency(dtl_latencies_ms)
                if lat_agg is not None:
                    dtl_metrics["latency_ms"] = lat_agg
                ds_result["systems"]["DTLGuard"] = {
                    "metrics": dtl_metrics,
                    "roc": _roc_points(y, dtl_probs),
                    "threshold": dtl_threshold,
                    "probs": np.asarray(dtl_probs),
                }
            except Exception as e:
                print(
                    f"  [DTLGuard failed on {ds_name}: {e}]",
                    file=sys.stderr,
                )

        # ── OR-ensemble: controls-core + the single best ML model ────
        # Deliberately simple (and stable): one rule-based system + one
        # data-driven system, OR-fused at the probability level. Excludes
        # VirtueGuard by design (it's a baseline we benchmark against,
        # not a building block). Excludes multi-ML ensembles by design
        # (two trees+embedding variants are too correlated to pay for
        # the extra inference cost).
        cc_probs = None
        cc_info = ds_result["systems"].get("Controls-core")
        if cc_info is not None and cc_info.get("probs") is not None:
            cc_probs = np.asarray(cc_info["probs"])

        ml_candidates = [
            (name, info)
            for name, info in ds_result["systems"].items()
            if info.get("probs") is not None
            and name not in ("Controls-core", "VirtueGuard", "DTLGuard")
        ]

        # Build OR-fused (member + CC) combos. Each combo lives under
        # ``ds_result["combos"]`` so it doesn't pollute the systems
        # matrix; the verdict-section renderer iterates this dict to
        # show selectable comparison rows vs VirtueGuard. Members:
        #   - DTLGuard (the controls-core ML detector) when present
        #   - every trained ML model in ``ml_candidates``
        # Skipped when the OR exactly equals one input (no new signal).
        ds_result["combos"] = {}
        if cc_probs is not None:
            cc_lat = (cc_info.get("metrics") or {}).get("latency_ms")

            combo_members: list[tuple[str, dict]] = []
            dtl_info = ds_result["systems"].get("DTLGuard")
            if dtl_info is not None and dtl_info.get("probs") is not None:
                combo_members.append(("DTLGuard", dtl_info))
            combo_members.extend(ml_candidates)

            for member_name, member_info in combo_members:
                member_probs = np.asarray(member_info["probs"])
                fused = np.maximum(cc_probs, member_probs)
                if (
                    np.allclose(fused, cc_probs)
                    or np.allclose(fused, member_probs)
                ):
                    continue
                preds = (fused >= 0.5).astype(int)
                m = _metrics(y, preds, fused)
                _enrich_metrics_with_ci_and_calibration(y, fused, m)

                # Combo latency = sum of member percentiles (worst-case
                # sequential). Both detectors run on every prompt; we
                # don't have access to per-sample paired timings here so
                # adding aggregates is the safest upper bound.
                member_lat = (
                    member_info.get("metrics") or {}
                ).get("latency_ms")
                if cc_lat is not None and member_lat is not None:
                    m["latency_ms"] = {
                        "p50_ms": float(
                            cc_lat["p50_ms"] + member_lat["p50_ms"],
                        ),
                        "p95_ms": float(
                            cc_lat["p95_ms"] + member_lat["p95_ms"],
                        ),
                        "p99_ms": float(
                            cc_lat["p99_ms"] + member_lat["p99_ms"],
                        ),
                        "mean_ms": float(
                            cc_lat["mean_ms"] + member_lat["mean_ms"],
                        ),
                        "n_samples": int(min(
                            cc_lat.get("n_samples", 0),
                            member_lat.get("n_samples", 0),
                        )),
                        "synthesized": True,
                    }

                combo_key = f"{member_name}+CC"
                ds_result["combos"][combo_key] = {
                    "metrics": m,
                    "threshold": 0.5,
                    "ensemble_members": [member_name, "Controls-core"],
                    "ensemble_strategy": "or",
                    "display_name": (
                        member_info.get("display_name") or member_name
                    ) + " + Controls-core",
                }

        # Backwards-compat: keep ``Ensemble-OR-best+cc`` populated under
        # ``systems`` for downstream code (matrix, ROC plots) that
        # expects this single highlighted combo. Pick the best ML
        # candidate by AUROC and reuse its combo metrics.
        if cc_probs is not None and ml_candidates:
            best_ml_name, best_ml_info = max(
                ml_candidates,
                key=lambda it: (it[1]["metrics"].get("auroc") or 0.0),
            )
            best_combo_key = f"{best_ml_name}+CC"
            best_combo = ds_result["combos"].get(best_combo_key)
            if best_combo is not None:
                # Re-derive probs/roc — kept on the systems entry so
                # ROC plots and ML-system iteration code continue to
                # work without combo-awareness.
                fused = np.maximum(
                    cc_probs, np.asarray(best_ml_info["probs"]),
                )
                ds_result["systems"]["Ensemble-OR-best+cc"] = {
                    "metrics": best_combo["metrics"],
                    "roc": _roc_points(y, fused),
                    "threshold": 0.5,
                    "probs": np.asarray(fused),
                    "ensemble_members": [best_ml_name, "Controls-core"],
                    "ensemble_strategy": "or",
                }

        # ── Picker-constrained OR-fusion subsets ─────────────────────
        # Enumerates only valid verdict-picker states:
        #   (CC?, DTL?, ≤1 PI model, ≤1 HC model)
        # See _build_picker_subsets docstring. Stored under
        # ``ds_result["picker_subsets"]`` keyed by canonical pipe-joined
        # sorted member list. The verdict JS reads the 4 picker
        # controls, builds the same key, and looks up.
        _build_picker_subsets(ds_result, y)

        # Δ vs baselines — paired-bootstrap pAUC@0.1 deltas for each
        # ML system against VG and Controls-core. Runs once per benchmark
        # so it sees every system that was scored above (including the
        # OR-ensemble).
        _attach_baseline_deltas(ds_result, y)

        results[ds_name] = ds_result

    if progress_callback:
        progress_callback("Done", total_datasets, total_datasets)

    # Tear down the JVM bridge cleanly. atexit also has it as a safety
    # net for the exceptional path; this happy-path close lets the JVM
    # release ~270 MB of RAM the moment we're done with it instead of at
    # interpreter exit (matters for back-to-back experiment runs).
    if vg is not None:
        try:
            vg.close()
        except Exception as e:
            print(f"[VG bridge cleanup failed: {e}]", file=sys.stderr)

    # Same for the controls-local-service pipe client. ``close()`` only
    # terminates the spawned service (if we spawned it); an externally
    # running service is left alone.
    if dtl is not None:
        try:
            dtl.close()
        except Exception as e:
            print(f"[DTL pipe client cleanup failed: {e}]", file=sys.stderr)

    model_names = [m["name"] for m in models]
    return {
        "model_names": model_names,
        "datasets": results,
        "baseline_status": baseline_status,
    }
