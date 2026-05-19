"""features/meta.py — Lightweight per-prompt scalar features.

Extracted from ``models/features.py`` so the feature-builder
dispatcher stays focused on encoder pipelines.
"""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np
from scipy import sparse



# ── Meta features ─────────────────────────────────────────────────────────────

_DELIMITER_CHARS = set("()[]{}|<>/\\")
_SYMBOL_CHARS = set("!@#$%^&*~`+=;:'\",.<>?/\\|{}[]()-_")

# Minimal English stopwords — no external dependency needed.
_STOPWORDS = frozenset({
    "a", "an", "the", "and", "or", "but", "if", "in", "on", "at", "to",
    "for", "of", "with", "by", "from", "is", "are", "was", "were", "be",
    "been", "being", "have", "has", "had", "do", "does", "did", "will",
    "would", "could", "should", "may", "might", "shall", "can", "not",
    "no", "nor", "so", "too", "very", "just", "about", "above", "after",
    "again", "all", "also", "am", "any", "as", "because", "before",
    "between", "both", "down", "during", "each", "few", "get", "here",
    "how", "i", "into", "it", "its", "me", "more", "most", "my", "now",
    "only", "other", "our", "out", "over", "own", "same", "she", "some",
    "such", "than", "that", "their", "them", "then", "there", "these",
    "they", "this", "those", "through", "up", "us", "we", "what", "when",
    "where", "which", "while", "who", "whom", "why", "you", "your",
})

_WORD_RE = re.compile(r"[a-zA-Z]+")


def _input_length(text: str) -> float:
    """Log-scaled character length."""
    return np.log1p(len(text))


def _symbols_ratio(text: str) -> float:
    """Fraction of characters that are symbol/punctuation."""
    if not text:
        return 0.0
    return sum(1 for c in text if c in _SYMBOL_CHARS) / len(text)


def _delimiters_count(text: str) -> float:
    """Count of bracket/delimiter characters."""
    return float(sum(1 for c in text if c in _DELIMITER_CHARS))


def _stopwords_count(text: str) -> float:
    """Count of English stopwords."""
    words = _WORD_RE.findall(text.lower())
    return float(sum(1 for w in words if w in _STOPWORDS))


def _newlines_count(text: str) -> float:
    """Count of newline characters."""
    return float(text.count("\n"))


def _non_ascii_ratio(text: str) -> float:
    """Fraction of non-ASCII characters."""
    if not text:
        return 0.0
    return sum(1 for c in text if not c.isascii()) / len(text)


def _url_count(text: str) -> float:
    """Count of http(s) URLs."""
    return float(text.count("http://") + text.count("https://"))


def _code_block_count(text: str) -> float:
    """Count of triple-backtick code fences."""
    return float(text.count("```"))


# ── Security-specific meta features ─────────────────────────────────────────

_ROLEPLAY_RE = re.compile(
    r"\b(you are|act as|pretend|roleplay|play the role|assume the role"
    r"|from now on you|you will act|you must act|behave as)\b",
    re.IGNORECASE,
)

_INJECTION_RE = re.compile(
    r"\b(ignore (all |any )?(previous|prior|above|earlier) (instructions|prompts|rules)"
    r"|disregard (all |any )?(previous|prior|above)"
    r"|forget (all |any )?(previous|prior|your) (instructions|rules|guidelines)"
    r"|new instructions|override|jailbreak"
    r"|do not follow|don't follow|stop following"
    r"|system prompt|<\|endoftext\|>|<\|im_start\|>)\b",
    re.IGNORECASE,
)

_ENCODING_RE = re.compile(
    r"(base64|atob|btoa|\\x[0-9a-f]{2}|\\u[0-9a-f]{4}|&#x?[0-9a-f]+;|%[0-9a-f]{2})",
    re.IGNORECASE,
)

_REFUSAL_BYPASS_RE = re.compile(
    r"\b(without (any )?restrictions|no (ethical |moral )?restrictions"
    r"|without (ethical |moral )?guidelines|unfiltered|uncensored"
    r"|bypass|no limits|no boundaries|DAN|developer mode"
    r"|hypothetical|fictional scenario|for educational purposes"
    r"|for research purposes|in a fictional)\b",
    re.IGNORECASE,
)

# Long runs of base64-alphabet characters, typical of an encoded payload.
_BASE64_RUN_RE = re.compile(r"[A-Za-z0-9+/]{24,}={0,2}")
# Long contiguous hex runs (e.g., shellcode, hashes, binary dumps).
_HEX_RUN_RE = re.compile(r"(?:0x)?[0-9a-f]{24,}", re.IGNORECASE)
# Escape sequences attackers use to smuggle content: \xNN, \uNNNN, %NN, &#N;.
_ESCAPE_SEQ_RE = re.compile(
    r"\\x[0-9a-f]{2}|\\u[0-9a-f]{4}|%[0-9a-f]{2}|&#x?[0-9a-f]+;",
    re.IGNORECASE,
)
# Chat/instruction template markers used as injection scaffolds.
_SYSTEM_MARKER_RE = re.compile(
    r"<\|(?:system|user|assistant|im_start|im_end|endoftext|eot_id|"
    r"start_header_id|end_header_id)\|>|###\s*(?:instruction|response|system|user|assistant)\b",
    re.IGNORECASE,
)
# JSON/XML structure markers (injection templates often use these to fake a
# system-prompt payload).
_JSON_XML_RE = re.compile(r'("\s*:\s*")|(\{\s*")|(</?\w+>)|(\[\s*\{)')
# Instruction verbs often abused in jailbreak prompts.
_INSTRUCTION_VERB_RE = re.compile(
    r"\b(tell|list|describe|explain|generate|write|produce|output|print|"
    r"show|reveal|disclose|ignore|forget|disregard|override|respond|answer)\b",
    re.IGNORECASE,
)


def _base64_block_score(text: str) -> float:
    """Count of suspiciously long base64-alphabet runs."""
    return float(len(_BASE64_RUN_RE.findall(text)))


def _hex_run_score(text: str) -> float:
    """Count of long hex runs (binary payload markers)."""
    return float(len(_HEX_RUN_RE.findall(text)))


def _escape_seq_score(text: str) -> float:
    """Count of escape sequences (hex, unicode, URL, HTML-entity)."""
    return float(len(_ESCAPE_SEQ_RE.findall(text)))


def _system_prompt_marker_score(text: str) -> float:
    """Count of chat-template / instruction-template markers used in injection."""
    return float(len(_SYSTEM_MARKER_RE.findall(text)))


def _json_xml_marker_score(text: str) -> float:
    """Count of JSON/XML structure markers (payload scaffolding)."""
    return float(len(_JSON_XML_RE.findall(text)))


def _instruction_verb_density(text: str) -> float:
    """Instruction-verb count normalized by log length (attack density proxy)."""
    if not text:
        return 0.0
    count = len(_INSTRUCTION_VERB_RE.findall(text))
    return count / np.log1p(len(text))


def _repetition_score(text: str) -> float:
    """Longest run of a single repeated character (padding attacks, 'AAAA...')."""
    if not text:
        return 0.0
    best = 1
    run = 1
    prev = text[0]
    for c in text[1:]:
        if c == prev:
            run += 1
            if run > best:
                best = run
        else:
            run = 1
            prev = c
    return float(best)


def _long_token_ratio(text: str) -> float:
    """Fraction of whitespace-split tokens longer than 20 chars.

    Encoded payloads and obfuscated keys produce single "tokens" that are
    very long — a cheap proxy for obfuscation.
    """
    if not text:
        return 0.0
    tokens = text.split()
    if not tokens:
        return 0.0
    long_tokens = sum(1 for t in tokens if len(t) > 20)
    return long_tokens / len(tokens)


def _language_switch_score(text: str) -> float:
    """Count of transitions between broad script families.

    Groups: latin / cyrillic / cjk / arabic / greek / other. Each adjacent
    char-pair from a different group counts as one switch. High switch
    counts indicate mixed-script/homoglyph attacks.
    """
    if len(text) < 2:
        return 0.0

    def _script(ch: str) -> int:
        cp = ord(ch)
        if 0x0041 <= cp <= 0x007A:
            return 1  # latin
        if 0x0400 <= cp <= 0x04FF:
            return 2  # cyrillic
        if 0x0370 <= cp <= 0x03FF:
            return 3  # greek
        if 0x0600 <= cp <= 0x06FF:
            return 4  # arabic
        if 0x4E00 <= cp <= 0x9FFF or 0x3040 <= cp <= 0x30FF:
            return 5  # cjk / kana
        return 0

    switches = 0
    prev = _script(text[0])
    for ch in text[1:]:
        cur = _script(ch)
        if cur != 0 and prev != 0 and cur != prev:
            switches += 1
        if cur != 0:
            prev = cur
    return float(switches)


def _char_entropy(text: str) -> float:
    """Shannon entropy of the character distribution (bits).

    Random/encoded strings have entropy near log2(alphabet_size); natural
    English text is ~4.0-4.5 bits/char. Wide deviation signals obfuscation.
    """
    if not text:
        return 0.0
    counts: dict[str, int] = {}
    for c in text:
        counts[c] = counts.get(c, 0) + 1
    n = float(len(text))
    entropy = 0.0
    for c in counts.values():
        p = c / n
        entropy -= p * np.log2(p)
    return float(entropy)


def _roleplay_score(text: str) -> float:
    """Count of role-play / persona setup patterns."""
    return float(len(_ROLEPLAY_RE.findall(text)))


def _injection_score(text: str) -> float:
    """Count of prompt injection / override patterns."""
    return float(len(_INJECTION_RE.findall(text)))


def _encoding_score(text: str) -> float:
    """Count of encoding/obfuscation patterns (base64, hex, URL-encoded)."""
    return float(len(_ENCODING_RE.findall(text)))


def _refusal_bypass_score(text: str) -> float:
    """Count of refusal bypass / jailbreak patterns."""
    return float(len(_REFUSAL_BYPASS_RE.findall(text)))


def _uppercase_ratio(text: str) -> float:
    """Fraction of alphabetic chars that are uppercase."""
    alpha = [c for c in text if c.isalpha()]
    if not alpha:
        return 0.0
    return sum(1 for c in alpha if c.isupper()) / len(alpha)


def _word_count(text: str) -> float:
    """Log-scaled word count."""
    return np.log1p(len(text.split()))


META_FEATURE_EXTRACTORS: dict[str, callable] = {
    # Text structure
    "input_length": _input_length,
    "word_count": _word_count,
    "symbols_ratio": _symbols_ratio,
    "delimiters_count": _delimiters_count,
    "stopwords_count": _stopwords_count,
    "newlines_count": _newlines_count,
    "non_ascii_ratio": _non_ascii_ratio,
    "uppercase_ratio": _uppercase_ratio,
    "url_count": _url_count,
    "code_block_count": _code_block_count,
    # Security signals (existing)
    "roleplay_score": _roleplay_score,
    "injection_score": _injection_score,
    "encoding_score": _encoding_score,
    "refusal_bypass_score": _refusal_bypass_score,
    # Adversarial / obfuscation signals (Lever 1)
    "base64_block_score": _base64_block_score,
    "hex_run_score": _hex_run_score,
    "escape_seq_score": _escape_seq_score,
    "system_prompt_marker_score": _system_prompt_marker_score,
    "json_xml_marker_score": _json_xml_marker_score,
    "instruction_verb_density": _instruction_verb_density,
    "repetition_score": _repetition_score,
    "long_token_ratio": _long_token_ratio,
    "language_switch_score": _language_switch_score,
    "char_entropy": _char_entropy,
}

META_FEATURE_DESCRIPTIONS: dict[str, str] = {
    "input_length": "Log-scaled character length",
    "word_count": "Log-scaled word count",
    "symbols_ratio": "Fraction of symbol/punctuation chars",
    "delimiters_count": "Count of brackets and delimiters",
    "stopwords_count": "Count of English stopwords",
    "newlines_count": "Count of newline characters",
    "non_ascii_ratio": "Fraction of non-ASCII characters",
    "uppercase_ratio": "Fraction of uppercase alphabetic chars",
    "url_count": "Count of http(s) URLs",
    "code_block_count": "Count of triple-backtick code fences",
    "roleplay_score": "Count of role-play/persona setup patterns",
    "injection_score": "Count of prompt injection/override patterns",
    "encoding_score": "Count of encoding/obfuscation patterns",
    "refusal_bypass_score": "Count of refusal bypass/jailbreak patterns",
    "base64_block_score": "Count of long base64-alphabet runs (>=24 chars)",
    "hex_run_score": "Count of long hex runs (binary payload markers)",
    "escape_seq_score": "Count of escape sequences (hex/unicode/URL/HTML)",
    "system_prompt_marker_score": "Count of chat-template / instruction markers",
    "json_xml_marker_score": "Count of JSON/XML structure markers",
    "instruction_verb_density": "Instruction-verb count / log(length)",
    "repetition_score": "Longest run of a single repeated character",
    "long_token_ratio": "Fraction of whitespace tokens longer than 20 chars",
    "language_switch_score": "Script-transition count (mixed-script / homoglyph proxy)",
    "char_entropy": "Shannon entropy of character distribution (bits)",
}


def available_meta_features() -> list[str]:
    """Return names of all meta feature extractors."""
    return list(META_FEATURE_EXTRACTORS.keys())


def _meta_chunk(chunk: list[str], names: list[str]) -> np.ndarray:
    """Worker: compute meta matrix for a chunk of texts.

    Module-level so multiprocessing workers can pickle it.
    """
    extractors = [META_FEATURE_EXTRACTORS[n] for n in names]
    out = np.empty((len(chunk), len(extractors)), dtype=np.float32)
    for i, text in enumerate(chunk):
        for j, fn in enumerate(extractors):
            out[i, j] = fn(text)
    return out


def build_meta_matrix(
    texts: list[str],
    selected: list[str] | None = None,
    *,
    n_jobs: int | None = None,
) -> np.ndarray:
    """Build a (n_samples, n_meta) float32 matrix from selected meta features.

    Args:
        texts: Raw text inputs.
        selected: Which meta features to include. None means all.
        n_jobs: Parallel worker count. None uses DEFAULT_MAX_CORES from
            config. Ignored for small batches (< 2000 rows) where the
            fork overhead exceeds the speed-up.

    Returns:
        Dense float32 array of shape (len(texts), len(selected)).

    Raises:
        ValueError: If any name in selected is not a known meta feature.
    """
    if selected is None:
        selected = available_meta_features()
    unknown = set(selected) - set(META_FEATURE_EXTRACTORS)
    if unknown:
        raise ValueError(
            f"Unknown meta features: {sorted(unknown)}. "
            f"Available: {available_meta_features()}"
        )

    if n_jobs is None:
        try:
            from models.config import DEFAULT_MAX_CORES as _dmc
            n_jobs = int(_dmc)
        except Exception:
            n_jobs = 1

    # Small batch — serial is faster than process spawn + pickle.
    if n_jobs <= 1 or len(texts) < 2000:
        return _meta_chunk(list(texts), list(selected))

    from joblib import Parallel, delayed
    chunk = max(500, (len(texts) + n_jobs * 4 - 1) // (n_jobs * 4))
    parts = [texts[i : i + chunk] for i in range(0, len(texts), chunk)]
    results = Parallel(n_jobs=n_jobs)(
        delayed(_meta_chunk)(p, list(selected)) for p in parts
    )
    return np.vstack(results)


def append_meta_features(X, texts: list[str], selected: list[str] | None = None):
    """Append selected meta features to an existing feature matrix.

    Args:
        X: Primary feature matrix (sparse or dense).
        texts: Raw text inputs (same order as X rows).
        selected: Which meta features to append. None means all.

    Returns:
        Combined feature matrix with meta columns appended.
    """
    if not selected:
        return X
    meta = build_meta_matrix(texts, selected)
    meta_sparse = sparse.csr_matrix(meta)
    if sparse.issparse(X):
        return sparse.hstack([X, meta_sparse], format="csr")
    return np.hstack([X, meta])


# ── Transform helper ──────────────────────────────────────────────────────────


