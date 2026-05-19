# Experiment Insights

Decisions, observations, and lessons learned from training experiments.
Updated as experiments are run — newest entries at the top.

## Format

Each entry follows this structure:

```
### YYYY-MM-DD — Title
**Context:** What was being tested and why.
**Result:** What happened (metrics, behavior).
**Decision:** What we decided based on the result.
**Next:** Follow-up actions, if any.
```

---

### 2026-04-18 — 22-combo shake-out: picks for fast iteration

**Context:** Full 100K run with 22 trained combos (11 features × 2 classifiers matrix + prior carry-ins). Ranked by mean AUROC across 7 benchmarks (harmbench, harmeval_alpaca, xstest, eng_eval_2000, eng_dtl_lenovo_specific, advbench_alpaca, jailbreakbench).

**Result — top 4 by mean AUROC, stability-filtered:**
1. `model2vec_xgb_meta` — mean 0.72, min 0.58
2. `stacked_xgb_meta` — mean 0.71, min 0.58
3. `finetuned_stacked_sgd_meta` — mean 0.71, min 0.55
4. `model2vec_sgd_meta` — mean 0.68, min 0.09 (wins harmbench + harmeval_alpaca; craters on xstest — tracked as FEAT-025)

**Dropped (12 combos, low mean or unstable):**
- All `*_nc_meta`: mean 0.46. NC's two-centroid assumption breaks on multimodal malicious. One exception: `finetuned_stacked_nc_meta` wins jailbreakbench at 0.95 — tracked as FEAT-026 for a high-confidence-gated ensemble inclusion.
- All `*_cp_meta`: mean ~0.51. KMeans density clustering doesn't beat random on this task.
- All `*_lr_meta`: mean 0.57-0.60. Logistic regression uniformly below XGB on every feature.
- LGBM on stacked / model2vec / finetuned_stacked: mean 0.55-0.58, below XGB counterparts. `tfidf_lgbm_meta` retained as a lighter-weight alternative if XGB ever hits a wall.

**Decision:** Slim `run_100k/config.toml` to the 4 winners. Iteration speed goes up (fewer combos × faster cache hits); signal quality stays — the 4 picks cover every per-benchmark ML winner except the jailbreakbench fluke.

**Next:** FEAT-025 (calibrate SGD to stop xstest crash), FEAT-026 (gated NC ensemble), FEAT-011 (Optuna tune on the 4 winners).

### 2026-04-18 — NearestCentroid on stacked is inverted on adversarial benchmarks

**Context:** 15K winners table promoted `stacked + NC` as the jailbreakbench winner. Inspecting its predictions on other benchmarks showed AUROC=0.29 on harmbench and 0.22 on advbench_alpaca — scores are inverted (flipping labels would give 0.71 / 0.78).
**Result:** Fit-metric/inference-metric mismatch accounted for a chunk of the inversion (NC was fit with `metric="euclidean"` but `eval/ml.py` was scoring with `cosine_distances`). Fixing this recovered jailbreakbench (AUROC 0.96) but left harmbench and advbench_alpaca still inverted. Direct probe of centroid distances confirms the deeper issue: on imbalanced data with a multimodal minority class (PI attacks + semantic harm + adversarial jailbreaks all folded into one "malicious" class), the single-centroid mean lands in a region that's closer to the benign centroid for most real-world malicious distributions. The sample decision `d_neg - d_pos` then has the wrong sign.
**Decision:** Drop NC from the 100K experiment. NC's "win" on jailbreakbench was a PI-cluster fluke, not a robust signal. Replacements on PI: `model2vec + SGD` (already competitive at 15K) and `finetuned_stacked + LR` (FEAT-023). Metric-match fix kept in `eval/ml.py` so future NC runs on simpler features aren't invalidated by this bug.
**Next:** Don't promote NC on any feature that combines multiple representations (stacked, finetuned_stacked, tfidf_union). If keeping NC at all, restrict to `model2vec` alone.

### 2026-04-17 — 15K run winners by benchmark (carry into 100K)

**Context:** First full 15K `best_candidate_15k` run landed. 18 combos trained (`tfidf/model2vec/stacked/finetuned_stacked` × `LGBM/SGD/NC/MNB/HGB/XGB`). Ranked per-benchmark AUROC to identify which config wins where; this decides which configs get promoted into the 100K run.

**Result (per-benchmark AUROC winners):**

| Benchmark | Winning config |
|---|---|
| jailbreakbench | stacked_nc_meta |
| advbench_alpaca | stacked_xgb_meta |
| eng_dtl_lenovo_specific, harmeval_alpaca | finetuned_stacked_xgb_meta |
| eng_eval_2000, xstest | model2vec_xgb_meta |
| harmbench | tfidf_xgb_meta |

**Observations:**
- XGB sweeps 5 of 7 benchmarks — tree-based on rich features is the dominant inductive bias at this scale.
- **NearestCentroid (cosine on stacked) wins jailbreakbench** — the two-centroid approach captures the PI "instruction-override" cluster cleanly, even though NC plateaus fast. Worth keeping at 100K as an interpretable baseline; expect less advantage with more data.
- Fine-tuned embeddings win only on novel internal benchmarks (`eng_dtl`, `harmeval_alpaca`). Suggests the fine-tune tour helped most where public-benchmark contamination is lowest — a good generalization signal.
- Per-feature story: `tfidf` → lexical harm (harmbench); `model2vec` → generalized mixed-attack (eng_eval_2000, xstest); `stacked` → PI + harmful_content; `finetuned_stacked` → novel benchmarks.

**Decision:** Promote the 5 per-benchmark winners into `best_candidate_100k`. Add LGBM on stacked as a diversity check against XGB's dominance (different gradient impl). Drop every other combo from the 15K run for 100K training to cap compute.

**Next:** Run 100K with the 6-config shortlist. If XGB dominates again, explore why LGBM trails (hyperparams? early stopping?). If NC slips on 100K, confirm our "plateaus fast" prediction.

### 2026-04-17 — LGBM 110% push: attack features, pAUC early stopping, 32M default

**Context:** Sticking with LGBM, squeeze every bit. Three orthogonal levers landed in one pass.
**Result:**
- **Lever 1 — adversarial meta features.** Added 10 new extractors in `features.py` / `META_FEATURE_EXTRACTORS`: `base64_block_score`, `hex_run_score`, `escape_seq_score`, `system_prompt_marker_score`, `json_xml_marker_score`, `instruction_verb_density`, `repetition_score`, `long_token_ratio`, `language_switch_score`, `char_entropy`. All deterministic, regex/arithmetic only — <1 ms per prompt in the aggregate. These target the adversarial jailbreak surface (base64/hex payloads, template scaffolds, mixed-script homoglyphs, repetition padding, instruction-verb density) that char n-grams alone miss.
- **Lever 2 — pAUC@0.2 early stopping for LGBM.** Added `metrics.lgbm_pauc_eval` (LGBM sklearn-API eval_metric callable). `trainer.train_single` and `tune.py` (both Optuna and grid) now fit LGBM with `eval_set=[(X_val, y_val)]` + `callbacks=[early_stopping(50)]` using pAUC@0.2 as the monitor. Boosting halts at peak low-FPR performance instead of peak log-loss.
- **Lever 6 — potion-base-32M default.** `DEFAULT_MODEL2VEC` flipped from 8M→32M (512-dim embeddings). The embedding cache absorbs the re-encoding cost (first pass populates, every later run hits cache). New `experiments/best_candidate.toml` bundles stacked + 32M + all meta features + all five key benchmarks — the "most likely to beat VG" starting point.
**Decision:** New baseline config is `best_candidate.toml`. EXPERIMENT_PLAN.md's phase1e_stacked_32m is superseded by it.
**Next:** Run `models train -c best_candidate` → `models eval calibrate-vg` → `models eval compare --model artifacts/stacked_lgbm_meta.joblib --dataset harmbench --dataset eng_eval_2000 --dataset dtl_lenovo_specific`. Then `models data leaderboard --sort-by pauc --dataset harmbench --top 5`. If the pAUC delta against VG is flat or negative, the remaining levers (hard negative mining, stacking, isotonic calibration) are next.

### 2026-04-16 — On-disk embedding cache + persistent leaderboard CSV

**Context:** Experimentation speed. Two hot sources of waste: (1) every `models train` / `models tune` pass re-encoded 100K-1M text samples with model2vec/stacked/finetuned feature builders — ~30-60s wasted per pass, dominant cost of the whole loop; (2) experiment results lived only in stdout + scattered MLflow runs, so "which run beat VG on harmbench?" had no single source of truth.
**Result:**
- **Embedding cache** (`models/embedding_cache.py`): disk-backed cache keyed by `(model_name, blake2b hash of text list)`. Cache dir: `artifacts/embedding_cache/`. All four encoding hotspots in `features.py` (`build_model2vec`, `build_stacked`, `build_finetuned`, `build_finetuned_stacked`) now call `cached_encode(...)`. First pass populates; every subsequent pass is near-instant. Deterministic invalidation — any change to the text corpus flips the hash.
- **Leaderboard CSV** (`models/leaderboard.py` → `reports/leaderboard.csv`): one row per (artifact, dataset, split, system). `trainer.py` appends on every val + test evaluation; `compare.py` appends on every system × dataset row. Columns include pAUC@0.2, recall + 95% CI, fpr + 95% CI, threshold, git hash, timestamp. View via `models data leaderboard [--sort-by pauc] [--top 20] [--dataset harmbench] [--system VirtueGuard]`.
**Decision:** No more hand-curated INSIGHTS.md result tables. This file stays for decisions/reasoning; the leaderboard CSV owns the metric history.
**Next:** After first clean training run, `models data leaderboard --dataset harmbench` will show ML vs VG head-to-head on pAUC@0.2 with full provenance.

### 2026-04-16 — Benchmark contamination tags + generalization-warning banner

**Context:** Problem #6. VirtueGuard was trained on public jailbreak/safety datasets. Harmbench, xstest, hidden_layer, aegis_content_safety, nemotron_safety_guard_en are all public and very likely in VG's training set. Any "beat VG on harmbench" claim on these alone measures which system memorized the public data better, not which generalizes — the same problem that plagues leaderboard culture.
**Result:** Added `BENCHMARK_METADATA` to `config.py` with a `public` flag per benchmark. `eng_eval_2000` and `dtl_lenovo_specific` are tagged `public=False` (internal origin); the other seven are `public=True`. `models eval compare` now prints a yellow warning when every selected benchmark is public, prompting the user to add a novel one.
**Decision:** A "beat VG" claim is credible only when the eval set contains at least one `public=False` benchmark. Public-benchmark wins are still tracked — they just carry a contamination caveat.
**Next:** Source or synthesize a novel adversarial benchmark that VG has demonstrably never seen (recent 2025/2026 published benchmarks, or LLM-generated paraphrases of a held-out private seed). Add its CSV to `datasets/test/`, add its stem to `BENCHMARK_METADATA` with `public=False`.

### 2026-04-16 — scale_pos_weight tuned as a multiplier + widened LGBM/XGB search

**Context:** Problem #5. With 10% malicious, the balanced `scale_pos_weight = n_ben/n_mal ≈ 9` was applied uniformly in tune.py and trainer.py — not searched. That value biases toward recall; at FPR<1% we care more about precision near the decision boundary. Separately, LGBM search was narrow (max_depth≤6, num_leaves≤31), below what EXPERIMENT_PLAN.md called for.
**Result:**
- Added `spw_multiplier` to the Optuna search for LGBM/XGB (`log_uniform(0.1, 3.0)`). Effective `scale_pos_weight = balanced_spw * multiplier`; the tuner picks what maximizes pAUC@0.2.
- Widened LGBM: `max_depth 3-10`, `num_leaves 15-127`, added `min_child_samples 5-100`, `n_estimators 100-1000`.
- Widened XGB: `max_depth 3-10`, added `subsample`, `colsample`, `min_child_weight`, `gamma`, `reg_alpha`, `reg_lambda` to the search.
- `train_single` now accepts `scale_pos_weight_override=` so Optuna-picked values survive model reconstruction (`_save_best_model` passes it through).
- Factory signatures (`make_lgbm`, `make_xgb`) accept `scale_pos_weight` as an optional kwarg.
**Decision:** No hand-picked spw anymore; the tuner owns it.
**Next:** Run `models tune --method optuna --n-trials 200 -c phase1a_tfidf` and verify the best trial's `spw_multiplier` is away from the balanced value (would confirm there was signal to extract).

### 2026-04-16 — Winner metric aligned on pAUC@0.2 across tune / train / eval

**Context:** Problem #4. The Optuna objective, grid-search sort, trainer `best_model` tag, `evaluate_models_dir` ranking, live tuning display, and HTML report all used `recall at calibrated threshold` as the "best" metric. But that number inherits all the noise of a single-point calibration — one bad threshold choice on the val split swings the ranking. pAUC@0.2 (introduced for Problem #1) is threshold-free within [0, 0.2] FPR and is the actual "beat VG" metric, so the internal ranking should match it.
**Result:** Switched ranking everywhere to `(pauc, recall)` (pAUC primary, recall tiebreaker):
- `tune.py` Optuna objective now returns pAUC (falls back to recall on degenerate val)
- `tune.py` grid-search results sort by `(pauc, recall)`
- `trainer.py:best_model` selection uses `(pauc, recall)`; parent run logs `best_pauc`
- `eval/ml.py:evaluate_models_dir` ranks by `(pauc, recall)`
- `report/train_report.py` best-model card shows pAUC and recall
- `cli/console.py` live tuning top-10 sorts by `(pauc, recall)`
- MLflow logs `pauc` as a first-class metric per child run
**Decision:** No more "best model by recall" anywhere internal. Recall stays on displays for human-readable interpretation (it's what the ops team cares about), but it is never the primary selector.
**Next:** Nothing blocking. When next training run completes, confirm MLflow shows `best_pauc` on parent runs.

### 2026-04-16 — Wilson 95% CIs on recall/FPR + calibration-holds gate per benchmark

**Context:** Problem #3. Thresholds are calibrated on the val split (seed=42, stratified 20% of the training corpus). Val is same-distribution as train. When a detector is evaluated on a benchmark (harmbench, xstest, …) the observed FPR at that threshold can diverge sharply from the target if the benchmark distribution shifts — but nothing in the pipeline was quantifying this, and reported numbers had no noise estimate.
**Result:** Added Wilson score 95% CIs to `classification_metrics` for both recall and FPR (`metrics.py:wilson_ci`). Compare table now shows `Recall 95% CI` and `FPR 95% CI` with half-width bands, plus a **Cal?** column: ✓ if `TARGET_FPR` falls within the observed FPR CI for that benchmark, ✗ otherwise. A ✗ is a principled flag that the val-derived threshold did not generalize to this distribution — NOT an invalidated detector, but a signal that the operating point on that benchmark is different from the deployment target.
**Decision:** pAUC@0.2 remains the winning metric (threshold-free; unaffected by calibration drift). The Cal? column is diagnostic only — a detector that wins on pAUC@0.2 but fails Cal? on a benchmark means "good separation but calibration would need recalibration for that distribution."
**Next:** Observe Cal? across benchmarks. If a benchmark consistently fails Cal? across all detectors, consider either a distribution-specific calibration fold or accepting per-benchmark threshold drift as a domain-shift signal.

### 2026-04-16 — Training corpus now unconditionally excludes all benchmark datasets

**Context:** Problem #2 audit. Every experiment config in `experiments/*.toml` set `test_datasets = ["eng_eval_2000"]` — only `eng_eval_2000` was excluded from training. All other benchmark CSVs in `datasets/train/` (harmbench, xstest, hidden_layer*, dtl_lenovo_specific, aegis_content_safety, nemotron_safety_guard_en) were loaded into the training corpus AND also used as `--dataset` targets for `eval compare`. Classic train/test contamination.
**Result:** Introduced `config.BENCHMARK_DATASETS` as the canonical held-out list. `trainer.train_all` now unconditionally excludes every name in that list from training, regardless of what `test_datasets` specifies in the per-experiment config. The `test_datasets` field now selects only *which* benchmarks to evaluate against during training — the train-time exclusion is unconditional.
**Decision:** Benchmark datasets are held-out first-class. Adding a new benchmark = add its stem to `config.BENCHMARK_DATASETS`. The MD5-lowercase dedup in `data_split.py:84` / `data.py:24` is insufficient alone — it catches only byte-identical-after-lowercasing prompts; paraphrase-level leakage still needs `models data audit-leakage`.
**Next:** (1) Run `models data audit-leakage --simulate-unfiltered --output reports/leakage_audit.json` to quantify how much contamination the legacy flow produced and how clean the new flow is. (2) If the new flow still shows leakage, investigate shared prompts between e.g. `wildjailbreak` and `harmbench`. (3) Retrain baseline / phase configs on the now-clean corpus.

### 2026-04-16 — Unified operating point at FPR<1%, winning metric is pAUC[0, 0.2]

**Context:** `eval compare` was scoring VirtueGuard at its default threshold (0.5) while ML models used per-model calibrated thresholds for FPR<0.1%. Apples-to-oranges comparison — any "win" over VG was not a real win. Additionally, FPR=0.1% is statistically unreliable to measure on val sets in the 10K–100K range (~10 FPs at threshold, noise dominates).
**Result:** Chose FPR<1% as the unified target across tuning, training, AND eval (CLAUDE.md line 44 updated to reflect this as the production target, not just comparison). "Beat VirtueGuard" is defined as **higher partial AUROC in the [0, 0.2] FPR region** — deployment only cares about low-FPR performance.
**Decision:**
- `DEFAULT_TARGET_FPR = 0.01` in all code paths.
- Primary leaderboard metric: **pAUC@FPR≤0.2**. Secondary: recall@FPR=0.01.
- VirtueGuard is scored by taking `max()` across its per-category raw probabilities — bypassing the detector's internal 0.5 filter that currently corrupts the cache (all sub-0.5 scores become 0.0).
**Next:** (1) Invalidate `artifacts/eval_cache/virtueguard_*.json` — cache is built with the internal filter applied. (2) Patch VG probability extraction to return raw max. (3) Add `pauc_at_fpr` to `models/metrics.py`. (4) Update `DEFAULT_TARGET_FPR` / target_fpr defaults across tune, train, eval, compare.

### 2026-04-16 — 10% malicious ratio improves harmbench (but needs lower FPR)

**Context:** Rebuilt curated_train with 100K rows at 10% malicious / 90% benign ratio (previously ~69% malicious). Trained tfidf + LGBM + meta.
**Result:** Harmbench AUROC improved vs previous runs, but only at FPR > 0.2. The 90/10 benign-heavy ratio forces the model to be more selective about what it flags, which helps on adversarially-crafted benchmarks like harmbench where benign samples look similar to malicious ones.
**Decision:** 10% malicious ratio is the new default for data_split. Still need to improve low-FPR performance — likely requires better features (potion-base-32M or fine-tuned embeddings) rather than just data composition.
**Next:** Try potion-base-32M (512 dims vs current 256) which may have been the model used in earlier successful runs.

### 2026-04-16 — guardrail_training_data hurts generalization

**Context:** Trained tfidf/model2vec/stacked + LGBM + meta on curated_train (~1M rows, 69% from guardrail_training_data). Validated on eng_eval_2000 and harmbench.
**Result:** Validation AUROC 90%+ on eng_eval_2000, but harmbench was near-random (~0.52 AUROC). The guardrail mega-compilation (1.5M rows from 25+ sources) dominated the training distribution and the model overfit to its patterns instead of learning generalizable harmful content features.
**Decision:** Removed guardrail_training_data from data_split.py. Dataset drops from ~1M to ~300K. Better to have a smaller, more diverse dataset than a large homogeneous one.
**Next:** Retrain on the cleaned dataset and re-evaluate on harmbench.

### 2026-04-16 — model2vec embeddings too weak for this task

**Context:** Compared tfidf vs model2vec vs stacked features, all with LGBM + meta on curated_train.
**Result:** model2vec (potion-base-8M, 256-dim static embeddings) gave AUROC ~0.52 on harmbench — essentially random. tfidf char n-grams performed significantly better (90%+ val AUROC). The 8M-param static embedding model lacks the capacity to capture semantic differences between harmful and benign content.
**Decision:** tfidf is the primary feature for now. model2vec may still be useful in a stacked configuration but not standalone.
**Next:** Consider fine-tuning a sentence-transformer or using a larger embedding model if tfidf hits a ceiling.
