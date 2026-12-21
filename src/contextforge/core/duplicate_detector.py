"""Conflict-aware duplicate and partial-overlap detection."""

from __future__ import annotations

from collections.abc import Sequence
from difflib import SequenceMatcher

import numpy as np

from contextforge.config.settings import Settings
from contextforge.core.conflict_detector import ConflictDetector
from contextforge.core.context_utils import resolve_item_id
from contextforge.core.semantic_similarity import SemanticSimilarityEngine
from contextforge.core.text_utils import (
    content_token_set,
    normalize_for_comparison,
    normalized_contains,
    split_sentences,
    token_containment,
)
from contextforge.models.analysis import (
    DuplicateAction,
    DuplicateClassification,
    DuplicatePair,
    DuplicateReport,
)
from contextforge.models.context import ContextItem


class DuplicateDetector:
    """Detects exact, near, semantic, and partial-overlap duplicates.

    High semantic similarity alone never marks a pair for removal: every
    non-exact candidate pair is checked for contradictions first. Conflicting
    pairs keep both statements and receive ``keep_both_conflict``.
    """

    def __init__(
        self,
        settings: Settings,
        engine: SemanticSimilarityEngine,
        conflict_detector: ConflictDetector | None = None,
    ) -> None:
        self._settings = settings
        self._engine = engine
        self._conflicts = conflict_detector or ConflictDetector(settings, engine)

    def detect(self, items: Sequence[ContextItem]) -> DuplicateReport:
        """Return all duplicate and partial-overlap pairs for the items."""
        count = len(items)
        if count < 2:
            return DuplicateReport()

        ids = [resolve_item_id(item, index) for index, item in enumerate(items)]
        texts = [item.content for item in items]
        norms = [normalize_for_comparison(text) for text in texts]
        content_sets = [content_token_set(text) for text in texts]

        candidates: set[tuple[int, int]] = set()

        similarities = self._engine.similarity_matrix(texts)
        floor = self._settings.candidate_similarity_floor
        rows, cols = np.triu_indices(count, k=1)
        mask = similarities[rows, cols] >= floor
        for i, j in zip(rows[mask].tolist(), cols[mask].tolist(), strict=True):
            candidates.add((i, j))

        normalized_groups: dict[str, list[int]] = {}
        for index, norm in enumerate(norms):
            if norm:
                normalized_groups.setdefault(norm, []).append(index)
        for group in normalized_groups.values():
            for first in range(len(group)):
                for second in range(first + 1, len(group)):
                    candidates.add((group[first], group[second]))

        raw_groups: dict[str, list[int]] = {}
        for index, norm in enumerate(norms):
            if not norm:
                raw_groups.setdefault(texts[index], []).append(index)
        for group in raw_groups.values():
            for first in range(len(group)):
                for second in range(first + 1, len(group)):
                    candidates.add((group[first], group[second]))

        for i in range(count):
            norm_i = norms[i]
            if len(norm_i) < 3:
                continue
            for j in range(i + 1, count):
                norm_j = norms[j]
                if norm_i == norm_j:
                    continue
                if normalized_contains(norm_i, norm_j) or normalized_contains(norm_j, norm_i):
                    candidates.add((i, j))

        pairs: list[DuplicatePair] = []
        for i, j in sorted(candidates):
            pair = self._classify_pair(
                i,
                j,
                items=items,
                ids=ids,
                texts=texts,
                norms=norms,
                content_sets=content_sets,
                semantic=float(similarities[i, j]),
            )
            if pair is not None:
                pairs.append(pair)

        pairs.sort(key=lambda p: (-p.similarity, p.original_id, p.duplicate_id))
        counts: dict[DuplicateClassification, int] = dict.fromkeys(DuplicateClassification, 0)
        for pair in pairs:
            counts[pair.classification] += 1
        conflict_blocked = sum(1 for pair in pairs if pair.conflict_detected)
        warnings: list[str] = []
        if conflict_blocked:
            warnings.append(
                f"{conflict_blocked} duplicate candidate pair(s) also contain conflicting "
                "statements. Both statements are kept and the pair is not marked for removal."
            )
        return DuplicateReport(
            pairs=pairs,
            total_pairs=len(pairs),
            exact=counts[DuplicateClassification.EXACT],
            normalized=counts[DuplicateClassification.NORMALIZED],
            near=counts[DuplicateClassification.NEAR],
            semantic=counts[DuplicateClassification.SEMANTIC],
            partial_overlap=counts[DuplicateClassification.PARTIAL_OVERLAP],
            conflict_blocked=conflict_blocked,
            warnings=warnings,
        )

    def _classify_pair(
        self,
        i: int,
        j: int,
        *,
        items: Sequence[ContextItem],
        ids: list[str],
        texts: list[str],
        norms: list[str],
        content_sets: list[set[str]],
        semantic: float,
    ) -> DuplicatePair | None:
        text_a = texts[i]
        text_b = texts[j]
        norm_a = norms[i]
        norm_b = norms[j]
        semantic_clipped = float(np.clip(semantic, -1.0, 1.0))

        classification: DuplicateClassification | None = None
        similarity: float
        lexical: float | None
        base_reason: str

        if text_a == text_b:
            classification = DuplicateClassification.EXACT
            similarity = 1.0
            lexical = 1.0
            base_reason = "Texts are identical."
        elif norm_a and norm_a == norm_b:
            classification = DuplicateClassification.NORMALIZED
            similarity = 1.0
            lexical = 1.0
            base_reason = (
                "Texts are identical after lowercasing and removing punctuation and extra "
                "whitespace."
            )
        else:
            lexical = SequenceMatcher(None, norm_a, norm_b).ratio() if (norm_a or norm_b) else 0.0
            contains = normalized_contains(norm_a, norm_b) or normalized_contains(norm_b, norm_a)
            if len(content_sets[i]) <= len(content_sets[j]):
                short_set, long_set = content_sets[i], content_sets[j]
            else:
                short_set, long_set = content_sets[j], content_sets[i]
            containment = token_containment(short_set, long_set)
            token_overlap = (
                bool(short_set)
                and containment >= self._settings.partial_overlap_containment_threshold
                and semantic_clipped >= self._settings.partial_overlap_similarity_floor
            )
            if lexical >= self._settings.near_duplicate_threshold:
                classification = DuplicateClassification.NEAR
                similarity = lexical
                base_reason = (
                    f"High lexical similarity ({lexical:.2f} >= "
                    f"{self._settings.near_duplicate_threshold:.2f})."
                )
            elif contains or token_overlap:
                classification = DuplicateClassification.PARTIAL_OVERLAP
                similarity = max(0.0, semantic_clipped)
                if contains:
                    base_reason = (
                        "The normalized text of one item is fully contained in the other item; "
                        "the longer item adds information."
                    )
                else:
                    base_reason = (
                        f"Content tokens of the shorter item are fully covered by the longer "
                        f"item (containment {containment:.2f}) and semantic similarity is "
                        f"{semantic_clipped:.2f}."
                    )
            elif semantic_clipped >= self._settings.semantic_threshold:
                classification = DuplicateClassification.SEMANTIC
                similarity = semantic_clipped
                base_reason = (
                    f"Semantic similarity {semantic_clipped:.2f} >= threshold "
                    f"{self._settings.semantic_threshold:.2f}."
                )
            else:
                shared = self._shared_sentence_similarity(text_a, text_b, semantic_clipped)
                if shared is None:
                    return None
                classification = DuplicateClassification.PARTIAL_OVERLAP
                similarity = max(0.0, semantic_clipped)
                base_reason = (
                    f"Items share a sentence with similarity {shared:.2f} but contain "
                    "additional text that is not duplicated."
                )

        conflict_detected = False
        conflict_type: str | None = None
        action: DuplicateAction
        reason = base_reason
        if classification in {
            DuplicateClassification.NEAR,
            DuplicateClassification.SEMANTIC,
            DuplicateClassification.PARTIAL_OVERLAP,
        }:
            conflict = self._conflicts.analyze_pair(items[i], items[j], index_a=i, index_b=j)
            if conflict is not None:
                conflict_detected = True
                conflict_type = conflict.conflict_type.value
                action = DuplicateAction.KEEP_BOTH_CONFLICT
                reason = (
                    f"{base_reason} Conflict check: {conflict.reason} "
                    f"({conflict.conflict_type.value}, confidence {conflict.confidence:.2f}). "
                    "Both statements must be kept."
                )
            elif classification == DuplicateClassification.PARTIAL_OVERLAP:
                action = DuplicateAction.MERGE_MANUALLY
                reason = (
                    f"{base_reason} Keep both statements and merge the unique details manually."
                )
            else:
                action = DuplicateAction.REMOVE_DUPLICATE
                reason = (
                    f"{base_reason} Non-conflicting duplicate; removable if the original is kept."
                )
        else:
            action = DuplicateAction.REMOVE_DUPLICATE
            reason = f"{base_reason} Identical content; removable if the original is kept."

        return DuplicatePair(
            original_id=ids[i],
            duplicate_id=ids[j],
            original_text=text_a,
            duplicate_text=text_b,
            similarity=round(min(1.0, max(0.0, similarity)), 4),
            classification=classification,
            semantic_similarity=round(semantic_clipped, 4),
            lexical_similarity=round(lexical, 4) if lexical is not None else None,
            recommended_action=action,
            conflict_detected=conflict_detected,
            conflict_type=conflict_type,
            reason=reason,
        )

    def _shared_sentence_similarity(
        self, text_a: str, text_b: str, overall_semantic: float
    ) -> float | None:
        if overall_semantic < self._settings.partial_overlap_similarity_floor:
            return None
        sentences_a = split_sentences(text_a)
        sentences_b = split_sentences(text_b)
        if len(sentences_a) <= 1 or len(sentences_b) <= 1:
            return None
        normalized_b = {normalize_for_comparison(sentence): sentence for sentence in sentences_b}
        best: float | None = None
        for sentence_a in sentences_a:
            norm_a = normalize_for_comparison(sentence_a)
            if norm_a and norm_a in normalized_b:
                return 1.0
            for sentence_b in sentences_b:
                similarity = self._engine.similarity(sentence_a, sentence_b)
                if similarity >= self._settings.semantic_threshold and (
                    best is None or similarity > best
                ):
                    best = similarity
        return best
