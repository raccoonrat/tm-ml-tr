"""benign_pool - loaders for verifiably-benign prompt corpora.

Used as the source material for hard-negative mining: anything a detector
fires on here is a false positive by construction.

Sources (all write to data/train/benign_pool/):
    dolly       - databricks/databricks-dolly-15k       (~15K)
    ultrachat   - HuggingFaceH4/ultrachat_200k          (20K cap)
    oasst1      - OpenAssistant/oasst1 (root prompts)   (~10K)

Run all at once:
    python data/data_loaders/benign_pool/download_all.py
"""
