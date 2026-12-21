"""Small, deterministic text helpers shared by analysis components.

These helpers are intentionally simple and dependency-free. Semantic decisions
are made with embeddings; these functions support exact matching, token
containment, sentence splitting, and negation stripping.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable

_WHITESPACE_RE = re.compile(r"\s+")
_NON_WORD_RE = re.compile(r"[^a-z0-9\s]+")
_TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?|\d+(?:\.\d+)*")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")

# Common English function words. They are removed before content-token
# comparison so that phrasing differences do not hide overlap.
STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "about",
        "above",
        "after",
        "again",
        "all",
        "am",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "because",
        "been",
        "before",
        "being",
        "below",
        "between",
        "both",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "doing",
        "down",
        "during",
        "each",
        "few",
        "for",
        "from",
        "further",
        "had",
        "has",
        "have",
        "having",
        "he",
        "her",
        "here",
        "hers",
        "herself",
        "him",
        "himself",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "itself",
        "just",
        "ma",
        "may",
        "me",
        "might",
        "more",
        "must",
        "most",
        "my",
        "myself",
        "no",
        "nor",
        "not",
        "now",
        "of",
        "off",
        "on",
        "once",
        "only",
        "or",
        "other",
        "our",
        "ours",
        "ourselves",
        "out",
        "over",
        "own",
        "please",
        "same",
        "shall",
        "she",
        "should",
        "so",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "theirs",
        "them",
        "themselves",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "to",
        "too",
        "under",
        "until",
        "up",
        "very",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
        "yours",
        "yourself",
        "yourselves",
    }
)


def normalize_whitespace(text: str) -> str:
    """Collapse all whitespace to single spaces and strip the ends."""
    return _WHITESPACE_RE.sub(" ", text).strip()


def normalize_for_comparison(text: str) -> str:
    """Normalize text for exact/normalized comparisons and containment checks.

    Lowercases, normalizes unicode quotes, removes punctuation, and collapses
    whitespace. The result is a space separated word sequence.
    """
    unicode_fixed = unicodedata.normalize("NFKC", text).replace("\u2019", "'")
    lowered = unicode_fixed.lower().replace("'", "")
    spaced = _NON_WORD_RE.sub(" ", lowered)
    return normalize_whitespace(spaced)


def normalized_contains(shorter_norm: str, longer_norm: str) -> bool:
    """Return True if the normalized shorter text is a whole-word substring."""
    if not shorter_norm or not longer_norm or shorter_norm == longer_norm:
        return False
    return f" {shorter_norm} " in f" {longer_norm} "


def split_sentences(text: str) -> list[str]:
    """Split text into non-empty sentences on terminal punctuation or newlines."""
    parts = _SENTENCE_SPLIT_RE.split(text.strip())
    return [part.strip() for part in parts if part.strip()]


def tokenize(text: str) -> list[str]:
    """Tokenize text into lowercase words and version-like numbers."""
    return _TOKEN_RE.findall(text.lower())


def content_tokens(text: str) -> list[str]:
    """Return tokens with common function words removed, in order."""
    return [token for token in tokenize(text) if token not in STOPWORDS]


def content_token_set(text: str) -> set[str]:
    """Return the set of content tokens for text."""
    return set(content_tokens(text))


def token_containment(shorter: set[str], longer: set[str]) -> float:
    """Return the fraction of ``shorter`` tokens that also occur in ``longer``."""
    if not shorter:
        return 0.0
    return len(shorter & longer) / len(shorter)


def token_jaccard(tokens_a: set[str], tokens_b: set[str]) -> float:
    """Return the Jaccard similarity of two token sets."""
    if not tokens_a and not tokens_b:
        return 1.0
    union = tokens_a | tokens_b
    if not union:
        return 0.0
    return len(tokens_a & tokens_b) / len(union)


def is_token_subset(tokens_a: set[str], tokens_b: set[str]) -> bool:
    """Return True if both sets are non-empty and ``tokens_a`` is a subset of ``tokens_b``."""
    return bool(tokens_a) and tokens_a <= tokens_b


def split_qualifier(rest: str) -> tuple[str, str | None]:
    """Split a directive remainder into an object and an optional qualifier phrase."""
    parts = re.split(r"\s+(?:for|in|as|on|to)\s+", rest.strip(), maxsplit=1)
    obj = parts[0]
    qualifier = parts[1] if len(parts) > 1 else None
    return obj, qualifier


def normalize_entity(text: str) -> str:
    """Normalize an entity phrase for comparisons (lowercase, no leading article)."""
    cleaned = normalize_for_comparison(text)
    return re.sub(r"^(?:the|a|an)\s+", "", cleaned)


def join_unique(values: Iterable[str], separator: str = "; ") -> str:
    """Join unique non-empty strings in first-seen order."""
    seen: set[str] = set()
    ordered: list[str] = []
    for value in values:
        if value and value not in seen:
            seen.add(value)
            ordered.append(value)
    return separator.join(ordered)
