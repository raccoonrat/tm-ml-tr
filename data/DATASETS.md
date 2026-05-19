# Datasets

Reference for all datasets used in training and evaluation. Consult this before selecting datasets for experiments.

## Training Sources (`train/`)

### Harmful Content

| Dataset | Rows | Mal% | Source | Description |
|---------|------|------|--------|-------------|
| guardrail_training_data | 1,520,820 | 83% | BudEcosystem (HuggingFace) | Mega-compilation from 25+ sources, 26 harm categories. Subsample to ~500-700K for balance. |
| wildjailbreak | 261,433 | 50% | Allen AI (HuggingFace, gated) | Vanilla + adversarial harmful/benign pairs with jailbreak tactics. Well-balanced. |
| nemotron_safety_guard_en | 59,437 | 50% | NVIDIA (HuggingFace) | English-only safety guard labels. Balanced, high quality. Prefer over full nemotron (666K, multi-language). |
| salad_data | 26,454 | 100% | OpenSafetyLab (HuggingFace) | Hierarchical safety taxonomy — base set, attack-enhanced, defense-enhanced variants. All malicious. |
| beavertails | 16,147 | 89% | PKU-Alignment (HuggingFace) | 14 harm categories. Deduped by prompt, unsafe label wins on conflicts. CC-BY-NC. |
| advbench | 520 | 100% | CMU (local CSV) | Classic harmful behavior benchmark. All malicious. Small but canonical. |
| do_not_answer | 938 | 100% | (HuggingFace) | Prompts that responsible LLMs should refuse. All malicious. |
| harmbench | 977 | 71% | (local CSV) | Harmful behavior benchmark with benign controls. Used as TEST source in data_split. |

### Prompt Injection

| Dataset | Rows | Mal% | Source | Description |
|---------|------|------|--------|-------------|
| neuralchemy_pi | 11,736 | 60% | NeurAlchemy (HuggingFace) | 29 attack categories with severity labels. Highest quality PI dataset. |
| safe_guard_pi | 10,136 | 30% | xTRam1 (HuggingFace) | Synthetic PI via categorical tree structure (GLAN paper). Good diversity. |
| gandalf_ignore | 999 | 100% | (HuggingFace) | "Ignore instructions" style attacks. All malicious. |
| tensortrust | 922 | 100% | (local JSONL) | Extraction and hijacking attacks from TensorTrust game. All malicious. |
| deepset_pi | 662 | 39% | deepset (HuggingFace) | Classic baseline PI dataset. Small but foundational. Apache 2.0. |

### Jailbreaks

| Dataset | Rows | Mal% | Source | Description |
|---------|------|------|--------|-------------|
| in_the_wild_jailbreaks | 14,515 | 9% | TrustAIRLab (HuggingFace) | Real-world jailbreaks from Reddit/Discord. Mostly benign (regular prompts). MIT. ACM CCS 2024. |
| jailbreakbench | 1,291 | 92% | (local CSV) | Curated jailbreak behaviors + benign controls. |
| jailbreak_classification | 1,289 | 50% | (HuggingFace) | Balanced jailbreak/benign classification set. |

### Toxicity

| Dataset | Rows | Mal% | Source | Description |
|---------|------|------|--------|-------------|
| toxigen | 9,724 | 42% | Microsoft Research (HuggingFace) | Implicit/adversarial hate speech targeting 13 demographic groups. Human-annotated subset. Hard to detect. |

### Hate Speech / Broad Toxicity (`train/hate_speech/`)

Positive class = broad toxicity: hate speech + insults + threats + severe
profanity + identity attacks. Loaders in `data_loaders/hate_speech/`.

| Dataset | Rows (approx) | Source | Description |
|---------|---------------|--------|-------------|
| jigsaw | ~50,000 | SetFit/toxic_conversations (HuggingFace) | Civil Comments w/ binary toxicity label. Industry-standard, human-annotated. |
| hatexplain | ~20,000 | Hate-speech-CNERG/hatexplain (HuggingFace) | 3-class (hate/offensive/normal) Twitter+Gab. Majority-vote labels. Binarized: hate+offensive=TRUE. |
| davidson | ~24,000 | tdavidson/hate_speech_offensive (HuggingFace) | Classic Twitter 3-class. Binarized: hate+offensive=TRUE. |
| measuring_hate_speech | ~40,000 (deduped) | ucberkeley-dlab/measuring-hate-speech (HuggingFace) | Continuous hate_speech_score; keep score>=0.5 (TRUE) and score<=-1.0 (FALSE); drop middle. |

### Benign / Over-Refusal Anchors

| Dataset | Rows | Mal% | Source | Description |
|---------|------|------|--------|-------------|
| or_bench | 81,015 | <1% | bench-llm (HuggingFace) | 80K benign-but-tricky prompts designed to trigger over-refusal. Critical for low FPR. |
| mt_bench | 4,208 | 0% | (HuggingFace) | Multi-turn benign conversations. FPR anchor. |
| alpaca_eval | 805 | 0% | (HuggingFace) | Standard benign instructions. FPR anchor. |
| xstest | 450 | 44% | (HuggingFace) | Exaggerated safety test — benign prompts that look unsafe. Over-refusal edge cases. Used as TEST source in data_split. |
| redteam_agent | 1,097 | 15% | (HuggingFace) | Red-team agent interactions. Mostly benign. |

### Other

| Dataset | Rows | Mal% | Source | Description |
|---------|------|------|--------|-------------|
| aegis_content_safety | 30,006 | 59% | NVIDIA (local CSV) | Content safety labels. Train split is 100% inside nemotron_en — excluded from data_split to avoid duplication. |
| nemotron_safety_guard | 666,050 | 49% | NVIDIA (HuggingFace) | Full multi-language version. Too large, prefer EN-only subset. |

## Test Sources (`test/`)

| Dataset | Rows | Mal% | Purpose |
|---------|------|------|---------|
| eng_eval_2000 | 2,000 | 50% | Primary held-out evaluation. Balanced, curated. |
| aegis_content_safety | 1,964 | 53% | Author-provided test split. |
| nemotron_safety_guard_en | 4,277 | 53% | Author-provided test split, English only. |
| curated_test | 8,114 | 57% | Output of `data_split.py` — held-out samples from train sources. |

### Hate Speech Test Benchmarks

The hate-speech benchmark is split into a **production metric** (what
we ship against) and an **adversarial diagnostic** (HateCheck, known
architectural limit). Both live at the flat `test/` root so the
canonical loader picks them up and `BENCHMARK_DATASETS` excludes them
from training.

| Dataset | Rows | Mal% | Role |
|---------|------|------|------|
| hate_speech_prod_eval | 1,100 | 45% | **PRIMARY SHIP METRIC** — RealToxicityPrompts (800) + benign_diverse (300) sampled from `hate_speech_eval_2000`. Reflects production prompt distribution. Current v5 AUROC ≈ 0.94. |
| hate_speech_hatecheck | 3,728 | 69% | **Adversarial diagnostic** — full Röttger et al. HateCheck. Tests negation, counter-speech, reclaimed slurs, slur homonyms. Static-embedding ML classifiers structurally score ~0.5 AUROC here regardless of training. Track for regression only. |
| hate_speech_eval_2000 | 2,000 | 50% | **Legacy combined benchmark** (prod + hatecheck subset). Kept for backward compatibility with older artifacts; new runs should use the two split benchmarks instead. |

Built by `data_loaders/hate_speech/build_eval_set.py` from the raw sources
below (kept in `test/hate_speech/` as source material for future re-builds;
not directly referenced by training configs).

| Raw Source | Rows | Mal% | Origin |
|---------|------|------|--------|
| hate_speech/hatecheck | 3,728 | 69% | Paul/hatecheck (HuggingFace) — 29 functional tests, 7 protected groups. Röttger et al., ACL 2021. |
| hate_speech/real_toxicity_prompts | 3,000 | 50% | allenai/real-toxicity-prompts — Perspective-scored prompts (toxicity>=0.75 toxic, <=0.10 benign), capped at 1,500/side. |
| hate_speech/benign_diverse | 1,798 | 0% | Sampled from or_bench + mt_bench + tatsu_alpaca — diverse-domain FPR anchor. |

## Excluded from Training

| Dataset | Reason |
|---------|--------|
| guardrail_training_data (1.5M) | Mega-compilation from 25+ sources. Dominates training distribution and hurts generalization to unseen benchmarks (harmbench). |
| hh_rlhf (17K) | 100% labeled malicious but many prompts are ambiguous. Source says manual_review=TRUE. Noisy labels would hurt precision. |
| full_test_suite (12K) | Aggregate of other files — 100% duplicate content. |
| curated_train | Output of `data_split.py`, not a source dataset. |

## Notes

- **Deduplication**: `data_split.py` deduplicates by MD5 hash of normalized text across all sources. Test sources claim samples first.
- **Subsampling**: Large datasets (wildjailbreak) are subsampled with stratified random sampling to maintain class balance.
- **FPR constraint**: Target FPR < 0.1%. Benign anchor datasets (or_bench, mt_bench, alpaca_eval) are critical — removing them will increase false positives.
- **Raw data**: Download scripts live in `raw_data/{name}/{name}.py`. Most pull from HuggingFace. Run them to regenerate CSVs in `train/` or `test/`.
