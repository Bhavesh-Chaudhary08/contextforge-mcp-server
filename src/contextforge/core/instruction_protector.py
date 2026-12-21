"""Instruction protection: identifies instructions that must never be dropped."""

from __future__ import annotations

import re
from collections.abc import Sequence

from contextforge.config.settings import Settings
from contextforge.core.context_utils import resolve_item_id
from contextforge.models.context import ContextItem, ContextRole, PriorityLevel
from contextforge.models.scoring import (
    InstructionProtectionReport,
    ProtectionAssessment,
    ProtectionReason,
)

_CONSTRAINT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("must", re.compile(r"\bmust\b", re.I)),
    ("shall", re.compile(r"\bshall\b", re.I)),
    ("required", re.compile(r"\b(?:require[sd]?|requiring|mandatory)\b", re.I)),
    ("prohibited", re.compile(r"\b(?:prohibit(?:ed|s)?|forbidden?|not\s+allowed)\b", re.I)),
    ("never", re.compile(r"\bnever\b", re.I)),
    ("always", re.compile(r"\balways\b", re.I)),
    ("do not", re.compile(r"\b(?:do|does|did)\s+not\b|\bdon'?t\b|\bdoesn'?t\b|\bdidn'?t\b", re.I)),
    (
        "must not",
        re.compile(
            r"\b(?:cannot|can'?t|may\s+not|must\s+not|mustn'?t|should\s+not|shouldn'?t)\b", re.I
        ),
    ),
    ("only", re.compile(r"\bonly\b", re.I)),
    ("ensure", re.compile(r"\bensure\b|\bmake\s+sure\b", re.I)),
    (
        "numeric bound",
        re.compile(
            r"\b(?:at\s+least|at\s+most|minimum|maximum|no\s+more\s+than|no\s+less\s+than|"
            r"up\s+to|within|do\s+not\s+exceed|must\s+not\s+exceed|no\s+later\s+than)\b",
            re.I,
        ),
    ),
    (
        "explicit marker",
        re.compile(r"\b(?:important|critical|constraint|rule|requirement)\s*:", re.I),
    ),
)

_NEGATIVE_START_RE = re.compile(
    r"^\s*(?:please\s+)?(?:do\s+not|don't|never|avoid|no\b|must\s+not|should\s+not|shall\s+not|"
    r"cannot|can't|forbid|prohibit)",
    re.I,
)


class InstructionProtector:
    """Classifies items as protected or unprotected without changing content."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def assess(self, item: ContextItem, index: int = 0) -> ProtectionAssessment:
        """Assess one item and explain the protection decision."""
        item_id = resolve_item_id(item, index)
        reasons: list[ProtectionReason] = []
        evidence: list[str] = []

        if item.role == ContextRole.SYSTEM:
            reasons.append(ProtectionReason.SYSTEM_ROLE)
            evidence.append("role is 'system'")
        if item.role == ContextRole.MANDATORY:
            reasons.append(ProtectionReason.MANDATORY_ROLE)
            evidence.append("role is 'mandatory'")
        if item.mandatory:
            reasons.append(ProtectionReason.MANDATORY_FLAG)
            evidence.append("mandatory flag is set")
        if item.metadata.get("protected") is True:
            reasons.append(ProtectionReason.PROTECTED_METADATA)
            evidence.append("metadata.protected is true")
        if item.priority is not None and item.priority >= PriorityLevel.HIGH:
            reasons.append(ProtectionReason.HIGH_PRIORITY)
            evidence.append(f"explicit priority is '{item.priority.name.lower()}'")

        text = item.content.replace("\u2019", "'")
        matched = [name for name, pattern in _CONSTRAINT_PATTERNS if pattern.search(text)]
        if matched:
            reasons.append(ProtectionReason.EXPLICIT_CONSTRAINT)
            evidence.append("constraint pattern(s): " + ", ".join(matched))
        if _NEGATIVE_START_RE.match(text):
            reasons.append(ProtectionReason.NEGATIVE_INSTRUCTION)
            evidence.append("starts with a negative directive")

        protected = bool(reasons)
        if protected:
            explanation = "Protected from removal because: " + "; ".join(evidence) + "."
        else:
            explanation = (
                "Not protected: no system or mandatory role, no explicit constraint pattern, "
                "no negative directive, and no high priority."
            )
        return ProtectionAssessment(
            item_id=item_id,
            protected=protected,
            reasons=reasons,
            evidence=evidence,
            explanation=explanation,
        )

    def detect(self, items: Sequence[ContextItem]) -> InstructionProtectionReport:
        """Assess every item and return the full protection report."""
        assessments = [self.assess(item, index) for index, item in enumerate(items)]
        protected_ids = [a.item_id for a in assessments if a.protected]
        unprotected_ids = [a.item_id for a in assessments if not a.protected]
        return InstructionProtectionReport(
            assessments=assessments,
            protected_ids=protected_ids,
            unprotected_ids=unprotected_ids,
            protected_count=len(protected_ids),
            unprotected_count=len(unprotected_ids),
        )
