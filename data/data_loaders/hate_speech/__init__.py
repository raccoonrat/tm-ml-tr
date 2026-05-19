"""hate_speech — loaders for broad toxicity detection (hate + insults + threats).

Train sources (→ data/train/hate_speech/):
    jigsaw, hatexplain, davidson, measuring_hate_speech

Test sources (→ data/test/hate_speech/):
    hatecheck, real_toxicity_prompts, benign_diverse

Run all at once:
    python data/data_loaders/hate_speech/download_all.py
"""
