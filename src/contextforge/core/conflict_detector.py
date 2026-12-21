"""Contradiction-aware conflict detection.

Detection combines explicit rules with embedding similarity:

* numeric bounds: a minimum above a compatible maximum is an incompatible constraint;
* explicit negation: one statement negates the other when the statements align
  closely after the negation marker is removed;
* opposite directives: antonym pairs such as enable/disable on the same topic;
* refinement guard: extra detail that only adds tokens is not a conflict;
* directive frames: different choices in the same directive form are reported
  as competing instructions or potential conflicts, never as direct contradictions.

Conflicts are reported with confidence and evidence. The detector never removes
or resolves statements.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from contextforge.config.settings import Settings
from contextforge.core.context_utils import resolve_item_id
from contextforge.core.semantic_similarity import SemanticSimilarityEngine
from contextforge.core.text_utils import (
    content_token_set,
    is_token_subset,
    normalize_entity,
    normalize_for_comparison,
    normalize_whitespace,
    split_qualifier,
    token_jaccard,
    tokenize,
)
from contextforge.models.analysis import Conflict, ConflictReport, ConflictType
from contextforge.models.context import ContextItem

NEGATION_RE = re.compile(
    r"\b(?:"
    r"do\s+not|don't|does\s+not|doesn't|did\s+not|didn't|"
    r"must\s+not|mustn't|should\s+not|shouldn't|shall\s+not|will\s+not|won't|"
    r"can\s+not|cannot|can't|could\s+not|couldn't|"
    r"never|avoid|avoiding|refrain\s+from|"
    r"prohibited|forbidden|forbids?|not\s+allowed|disallows?|disallowed|rejects?|denies?|denied|"
    r"no\s+longer|"
    r"no(?!\s+(?:later|more|less|fewer|greater|smaller|longer|earlier|higher|lower)\b)|"
    r"not(?!\s+(?:only|more|less|fewer|later|greater|longer|earlier|higher|lower|exceed)\b)"
    r")\b",
    re.I,
)

_ANTONYM_FAMILIES: dict[str, frozenset[str]] = {
    "enable": frozenset({"enable", "enables", "enabled", "enabling"}),
    "disable": frozenset({"disable", "disables", "disabled", "disabling"}),
    "allow": frozenset(
        {"allow", "allows", "allowed", "allowing", "permit", "permits", "permitted", "permitting"}
    ),
    "forbid": frozenset(
        {
            "forbid",
            "forbids",
            "forbidden",
            "forbidding",
            "prohibit",
            "prohibits",
            "prohibited",
            "prohibiting",
            "disallow",
            "disallows",
            "disallowed",
            "disallowing",
            "deny",
            "denies",
            "denied",
            "denying",
            "block",
            "blocks",
            "blocked",
            "blocking",
            "prevent",
            "prevents",
            "prevented",
            "preventing",
        }
    ),
    "include": frozenset({"include", "includes", "included", "including"}),
    "exclude": frozenset({"exclude", "excludes", "excluded", "excluding"}),
    "require": frozenset(
        {
            "require",
            "requires",
            "required",
            "requiring",
            "mandate",
            "mandates",
            "mandated",
            "mandating",
            "mandatory",
        }
    ),
    "optional": frozenset({"optional"}),
    "accept": frozenset({"accept", "accepts", "accepted", "accepting"}),
    "reject": frozenset({"reject", "rejects", "rejected", "rejecting"}),
    "add": frozenset({"add", "adds", "added", "adding"}),
    "remove": frozenset(
        {"remove", "removes", "removed", "removing", "delete", "deletes", "deleted", "deleting"}
    ),
    "increase": frozenset({"increase", "increases", "increased", "increasing"}),
    "decrease": frozenset(
        {
            "decrease",
            "decreases",
            "decreased",
            "decreasing",
            "reduce",
            "reduces",
            "reduced",
            "reducing",
        }
    ),
    "always": frozenset({"always"}),
    "never": frozenset({"never"}),
    "synchronous": frozenset({"synchronous", "sync"}),
    "asynchronous": frozenset({"asynchronous", "async"}),
    "public": frozenset({"public"}),
    "private": frozenset({"private"}),
    "stateful": frozenset({"stateful"}),
    "stateless": frozenset({"stateless"}),
    "minimize": frozenset({"minimize", "minimizes", "minimized", "minimizing"}),
    "maximize": frozenset({"maximize", "maximizes", "maximized", "maximizing"}),
}

_ANTONYM_PAIRS: frozenset[frozenset[str]] = frozenset(
    {
        frozenset(("enable", "disable")),
        frozenset(("allow", "forbid")),
        frozenset(("include", "exclude")),
        frozenset(("require", "forbid")),
        frozenset(("require", "optional")),
        frozenset(("accept", "reject")),
        frozenset(("add", "remove")),
        frozenset(("increase", "decrease")),
        frozenset(("always", "never")),
        frozenset(("synchronous", "asynchronous")),
        frozenset(("public", "private")),
        frozenset(("stateful", "stateless")),
        frozenset(("minimize", "maximize")),
    }
)

_WORD_TO_FAMILY: dict[str, str] = {
    word: family for family, words in _ANTONYM_FAMILIES.items() for word in words
}

_DIRECTIVE_START_RE = re.compile(
    r"^\s*(?:please\s+)?(?:(?:you\s+)?(?:must|should|shall|have\s+to)\s+)?"
    r"(?P<verb>use|choose|adopt|select|pick|prefer|go\s+with|stick\s+with|"
    r"build\s+(?:it\s+|the\s+\w+\s+)?with|implement\s+(?:it\s+|the\s+\w+\s+)?with|"
    r"write\s+(?:it\s+|the\s+\w+\s+)?in)\s+(?P<rest>.+?)\s*[.!]?\s*$",
    re.I,
)
_DIRECTIVE_PASSIVE_RE = re.compile(
    r"^\s*(?P<object>.+?)\s+(?:should|must|shall)\s+be\s+used"
    r"(?:\s+(?P<qualifier>(?:for|in|as|on|to)\s+.+?))?\s*[.!]?\s*$",
    re.I,
)

_NUM = r"(?P<value>\d+(?:\.\d+)?)"
_MIN_PATTERNS = tuple(
    re.compile(pattern, re.I)
    for pattern in (
        r"\bat\s+least\s+" + _NUM,
        r"\bminimum\b[^0-9]{0,30}?" + _NUM,
        r"\bno\s+less\s+than\s+" + _NUM,
        r"\bnot\s+less\s+than\s+" + _NUM,
        r"\bno\s+fewer\s+than\s+" + _NUM,
        r"(?:>=|≥)\s*" + _NUM,
    )
)
_MAX_PATTERNS = tuple(
    re.compile(pattern, re.I)
    for pattern in (
        r"\bat\s+most\s+" + _NUM,
        r"\bmaximum\b[^0-9]{0,30}?" + _NUM,
        r"\bno\s+more\s+than\s+" + _NUM,
        r"\bnot\s+more\s+than\s+" + _NUM,
        r"\bup\s+to\s+" + _NUM,
        r"\blimit(?:ed)?\b[^0-9]{0,20}?\bto\s+" + _NUM,
        r"\bwithin\s+" + _NUM,
        r"\b(?:do\s+not|don't|must\s+not|should\s+not|never)\s+exceed\s+" + _NUM,
        r"(?:<=|≤)\s*" + _NUM,
    )
)
_UNIT_STOPWORDS = frozenset(
    {
        "per",
        "of",
        "and",
        "or",
        "the",
        "a",
        "an",
        "is",
        "are",
        "to",
        "for",
        "in",
        "on",
        "that",
        "this",
        "with",
        "must",
        "should",
        "when",
        "if",
        "as",
        "by",
    }
)


@dataclass(frozen=True)
class _NumericBound:
    kind: str  # "min" or "max"
    value: float
    unit: str | None


@dataclass(frozen=True)
class _DirectiveFrame:
    obj: str
    qualifier: str | None


def has_negation(text: str) -> bool:
    """Return True when the text contains an explicit negation marker."""
    normalized = text.replace("\u2019", "'")
    return NEGATION_RE.search(normalized) is not None


def strip_negations(text: str) -> str:
    """Remove explicit negation markers from the text."""
    normalized = text.replace("\u2019", "'")
    stripped = NEGATION_RE.sub(" ", normalized)
    return normalize_whitespace(stripped)


def _extract_unit(text: str, match: re.Match[str]) -> str | None:
    remainder = text[match.end() :].lstrip()
    unit_match = re.match(r"([A-Za-z%][A-Za-z%]*)", remainder)
    if unit_match is None:
        return None
    unit = unit_match.group(1).lower()
    if unit in _UNIT_STOPWORDS:
        return None
    if len(unit) > 3 and unit.endswith("s") and not unit.endswith("ss"):
        unit = unit[:-1]
    return unit


def extract_bounds(text: str) -> list[_NumericBound]:
    """Extract numeric minimum/maximum constraints from text."""
    bounds: set[_NumericBound] = set()
    for pattern in _MIN_PATTERNS:
        for match in pattern.finditer(text):
            bounds.add(
                _NumericBound(
                    kind="min",
                    value=float(match.group("value")),
                    unit=_extract_unit(text, match),
                )
            )
    for pattern in _MAX_PATTERNS:
        for match in pattern.finditer(text):
            bounds.add(
                _NumericBound(
                    kind="max",
                    value=float(match.group("value")),
                    unit=_extract_unit(text, match),
                )
            )
    return sorted(bounds, key=lambda b: (b.kind, b.value, b.unit or ""))


def _units_compatible(unit_a: str | None, unit_b: str | None) -> bool:
    return unit_a is None or unit_b is None or unit_a == unit_b


def _parse_directive(text: str) -> _DirectiveFrame | None:
    cleaned = text.replace("\u2019", "'").strip()
    match = _DIRECTIVE_START_RE.match(cleaned)
    if match is not None:
        obj_part, qualifier_part = split_qualifier(match.group("rest"))
    else:
        passive = _DIRECTIVE_PASSIVE_RE.match(cleaned)
        if passive is None:
            return None
        obj_part = passive.group("object")
        qualifier_part = passive.group("qualifier")
        if qualifier_part is not None:
            qualifier_part = re.sub(r"^(?:for|in|as|on|to)\s+", "", qualifier_part, flags=re.I)
    obj = normalize_entity(obj_part)
    if not obj:
        return None
    qualifier: str | None = None
    if qualifier_part is not None:
        qual_norm = normalize_whitespace(qualifier_part).strip(" .!?")
        qualifier = qual_norm or None
    return _DirectiveFrame(obj=obj, qualifier=qualifier)


def _has_number(tokens: list[str]) -> bool:
    return any(token[0].isdigit() for token in tokens if token)


class ConflictDetector:
    """Detects direct contradictions, incompatible constraints, and competing instructions."""

    def __init__(self, settings: Settings, engine: SemanticSimilarityEngine) -> None:
        self._settings = settings
        self._engine = engine

    def analyze_pair(
        self,
        item_a: ContextItem,
        item_b: ContextItem,
        *,
        index_a: int = 0,
        index_b: int = 1,
    ) -> Conflict | None:
        """Analyze two context items for a conflict."""
        outcome = self._analyze_texts(item_a.content, item_b.content)
        if outcome is None:
            return None
        conflict_type, confidence, is_direct, reason, evidence = outcome
        return Conflict(
            item_a_id=resolve_item_id(item_a, index_a),
            item_b_id=resolve_item_id(item_b, index_b),
            text_a=item_a.content,
            text_b=item_b.content,
            conflict_type=conflict_type,
            confidence=confidence,
            is_direct=is_direct,
            reason=reason,
            evidence=evidence,
        )

    def detect(self, items: Sequence[ContextItem]) -> ConflictReport:
        """Detect all conflicts in a list of context items."""
        count = len(items)
        if count < 2:
            return ConflictReport()
        texts = [item.content for item in items]

        negation_flags = [has_negation(text) for text in texts]
        bounds = [extract_bounds(text) for text in texts]
        frames = [_parse_directive(text) for text in texts]
        families: list[set[str]] = []
        for text in texts:
            tokens = tokenize(text)
            families.append(
                {_WORD_TO_FAMILY[token] for token in tokens if token in _WORD_TO_FAMILY}
            )

        candidates: set[tuple[int, int]] = set()

        def add_pair(first: int, second: int) -> None:
            if first == second:
                return
            candidates.add((first, second) if first < second else (second, first))

        bound_indices = [index for index, value in enumerate(bounds) if value]
        for position, first in enumerate(bound_indices):
            for second in bound_indices[position + 1 :]:
                add_pair(first, second)

        frame_indices = [index for index, value in enumerate(frames) if value is not None]
        for position, first in enumerate(frame_indices):
            for second in frame_indices[position + 1 :]:
                add_pair(first, second)

        for family_pair in _ANTONYM_PAIRS:
            family_a, family_b = sorted(family_pair)
            side_a = [index for index, fams in enumerate(families) if family_a in fams]
            side_b = [index for index, fams in enumerate(families) if family_b in fams]
            for first in side_a:
                for second in side_b:
                    add_pair(first, second)

        if any(negation_flags):
            sims = self._engine.similarity_matrix(texts)
            floor = self._settings.negation_candidate_floor
            for i in range(count):
                for j in range(i + 1, count):
                    if negation_flags[i] != negation_flags[j] and float(sims[i, j]) >= floor:
                        add_pair(i, j)

        conflicts: list[Conflict] = []
        for i, j in sorted(candidates):
            conflict = self.analyze_pair(items[i], items[j], index_a=i, index_b=j)
            if conflict is not None:
                conflicts.append(conflict)
        return self._build_report(conflicts)

    @staticmethod
    def _build_report(conflicts: list[Conflict]) -> ConflictReport:
        counts: dict[str, int] = {}
        for conflict in conflicts:
            key = conflict.conflict_type.value
            counts[key] = counts.get(key, 0) + 1
        direct = sum(1 for conflict in conflicts if conflict.is_direct)
        return ConflictReport(
            conflicts=conflicts,
            total=len(conflicts),
            direct_count=direct,
            potential_count=len(conflicts) - direct,
            counts_by_type=counts,
        )

    def _analyze_texts(
        self, text_a: str, text_b: str
    ) -> tuple[ConflictType, float, bool, str, list[str]] | None:
        bounds_a = extract_bounds(text_a)
        bounds_b = extract_bounds(text_b)
        if bounds_a and bounds_b:
            bound_conflict, evaluated = self._check_bounds(bounds_a, bounds_b)
            if bound_conflict is not None:
                return bound_conflict
            if evaluated:
                return None

        neg_a = has_negation(text_a)
        neg_b = has_negation(text_b)
        if neg_a != neg_b:
            neg_text = text_a if neg_a else text_b
            pos_text = text_b if neg_a else text_a
            core_neg = strip_negations(neg_text)
            core_pos = normalize_whitespace(pos_text.replace("\u2019", "'"))
            neg_norm = normalize_for_comparison(core_neg)
            pos_norm = normalize_for_comparison(core_pos)
            if neg_norm and neg_norm == pos_norm:
                core_similarity = 1.0
                evidence = [
                    "statements are identical after removing the negation marker",
                    "negation appears in the " + ("first" if neg_a else "second") + " statement",
                ]
            else:
                core_similarity = self._engine.similarity(core_neg, core_pos)
                evidence = [
                    f"core similarity {core_similarity:.2f}",
                    f"threshold {self._settings.negation_core_threshold:.2f}",
                    "negation appears in the " + ("first" if neg_a else "second") + " statement",
                ]
            if core_similarity >= self._settings.negation_core_threshold:
                confidence = min(0.97, round(0.75 + 0.2 * core_similarity, 2))
                return (
                    ConflictType.DIRECT_CONTRADICTION,
                    confidence,
                    True,
                    "One statement explicitly negates the other: both statements match closely "
                    "after the negation marker is removed.",
                    evidence,
                )
            if core_similarity >= self._settings.negation_potential_threshold:
                return (
                    ConflictType.POTENTIAL_CONFLICT,
                    0.45,
                    False,
                    "One statement contains an explicit negation and aligns only partially with "
                    "the other statement. Review both statements manually.",
                    [
                        f"core similarity {core_similarity:.2f}",
                        f"below direct threshold {self._settings.negation_core_threshold:.2f}",
                    ],
                )

        antonym = self._check_antonyms(text_a, text_b)
        if antonym is not None:
            family_pair, overlap = antonym
            return (
                ConflictType.DIRECT_CONTRADICTION,
                0.88,
                True,
                f"Opposite directives ('{family_pair[0]}' vs '{family_pair[1]}') on the same "
                "topic.",
                [
                    f"antonym families {family_pair[0]}/{family_pair[1]}",
                    f"token overlap {overlap:.2f}",
                ],
            )

        tokens_a = content_token_set(text_a)
        tokens_b = content_token_set(text_b)
        if is_token_subset(tokens_a, tokens_b) or is_token_subset(tokens_b, tokens_a):
            # One statement only adds detail to the other: refinement, not a conflict.
            return None

        frame_a = _parse_directive(text_a)
        frame_b = _parse_directive(text_b)
        if frame_a is not None and frame_b is not None:
            return self._compare_directives(frame_a, frame_b)
        return None

    def _check_bounds(
        self, bounds_a: list[_NumericBound], bounds_b: list[_NumericBound]
    ) -> tuple[tuple[ConflictType, float, bool, str, list[str]] | None, bool]:
        evaluated = False
        for first, second in ((bounds_a, bounds_b), (bounds_b, bounds_a)):
            for min_bound in (b for b in first if b.kind == "min"):
                for max_bound in (b for b in second if b.kind == "max"):
                    if not _units_compatible(min_bound.unit, max_bound.unit):
                        continue
                    evaluated = True
                    if min_bound.value > max_bound.value:
                        unit = min_bound.unit or max_bound.unit or "unspecified units"
                        return (
                            (
                                ConflictType.INCOMPATIBLE_CONSTRAINT,
                                0.92,
                                True,
                                f"Minimum required value {min_bound.value:g} exceeds maximum "
                                f"allowed value {max_bound.value:g} ({unit}).",
                                [
                                    f"minimum {min_bound.value:g}",
                                    f"maximum {max_bound.value:g}",
                                    f"unit {unit}",
                                ],
                            ),
                            True,
                        )
        return None, evaluated

    def _check_antonyms(self, text_a: str, text_b: str) -> tuple[tuple[str, str], float] | None:
        tokens_a = tokenize(text_a)
        tokens_b = tokenize(text_b)
        families_a = {_WORD_TO_FAMILY[t] for t in tokens_a if t in _WORD_TO_FAMILY}
        families_b = {_WORD_TO_FAMILY[t] for t in tokens_b if t in _WORD_TO_FAMILY}
        for family_a in sorted(families_a):
            for family_b in sorted(families_b):
                if family_a == family_b:
                    continue
                if frozenset((family_a, family_b)) not in _ANTONYM_PAIRS:
                    continue
                pair = (family_a, family_b)
                set_a = _canonical_content_tokens(tokens_a, pair)
                set_b = _canonical_content_tokens(tokens_b, pair)
                overlap = token_jaccard(set_a, set_b)
                extra_a = len(set_a - set_b)
                extra_b = len(set_b - set_a)
                subset_with_one_extra = (is_token_subset(set_a, set_b) and extra_b <= 1) or (
                    is_token_subset(set_b, set_a) and extra_a <= 1
                )
                if (
                    set_a == set_b
                    or overlap >= self._settings.antonym_overlap_threshold
                    or subset_with_one_extra
                ):
                    return pair, overlap
        return None

    def _compare_directives(
        self, frame_a: _DirectiveFrame, frame_b: _DirectiveFrame
    ) -> tuple[ConflictType, float, bool, str, list[str]] | None:
        if frame_a.obj == frame_b.obj:
            return None
        tokens_a = tokenize(frame_a.obj)
        tokens_b = tokenize(frame_b.obj)
        if (
            len(tokens_a) >= 2
            and len(tokens_b) >= 2
            and tokens_a[0] == tokens_b[0]
            and _has_number(tokens_a)
            and _has_number(tokens_b)
        ):
            return (
                ConflictType.COMPETING_INSTRUCTION,
                0.65,
                False,
                f"Both statements choose different versions or values of '{tokens_a[0]}'; "
                "this may be a competing instruction.",
                [f"option '{frame_a.obj}' vs '{frame_b.obj}'"],
            )
        if frame_a.qualifier is not None and frame_b.qualifier is not None:
            qualifier_similarity = self._engine.similarity(frame_a.qualifier, frame_b.qualifier)
            if qualifier_similarity >= self._settings.directive_qualifier_threshold:
                return (
                    ConflictType.COMPETING_INSTRUCTION,
                    0.60,
                    False,
                    "Both statements choose different options for a similar context; this may "
                    "be a competing implementation choice, not a direct contradiction.",
                    [
                        f"option '{frame_a.obj}' vs '{frame_b.obj}'",
                        f"qualifier similarity {qualifier_similarity:.2f}",
                    ],
                )
            return None
        if frame_a.qualifier is None and frame_b.qualifier is None:
            return (
                ConflictType.COMPETING_INSTRUCTION,
                0.60,
                False,
                "Both statements choose a different option using the same directive form; this "
                "may be a competing implementation choice, not a direct contradiction.",
                [f"option '{frame_a.obj}' vs '{frame_b.obj}'"],
            )
        # Only one statement carries a qualifier: there is not enough evidence to
        # call this a competing instruction, so no conflict is reported.
        return None


def _canonical_content_tokens(tokens: list[str], pair: tuple[str, str]) -> set[str]:
    canonical: set[str] = set()
    for token in tokens:
        if token in {
            "the",
            "a",
            "an",
            "and",
            "or",
            "to",
            "of",
            "for",
            "in",
            "on",
            "at",
            "by",
            "is",
            "are",
            "be",
            "been",
            "being",
            "was",
            "were",
            "this",
            "that",
            "these",
            "those",
            "it",
            "its",
            "with",
            "from",
            "as",
            "should",
            "must",
            "shall",
            "may",
            "will",
            "would",
            "can",
            "could",
            "please",
            "not",
            "do",
            "does",
            "did",
        }:
            continue
        family = _WORD_TO_FAMILY.get(token)
        if family in pair:
            canonical.add("__antonym__")
        else:
            canonical.add(token)
    return canonical
