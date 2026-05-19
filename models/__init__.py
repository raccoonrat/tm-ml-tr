"""ml-training: ML training and evaluation for AI security controls."""

# Bump csv field-size cap once for the whole process — Python's default
# 128 KB cap blows up on long jailbreak prompts, multi-turn merges, or
# raw-HTML payloads inside the training corpus
# (`_csv.Error: field larger than field limit (131072)`).
import csv as _csv
import sys as _sys

_csv.field_size_limit(min(_sys.maxsize, 2**31 - 1))

__version__ = "0.1.0"
