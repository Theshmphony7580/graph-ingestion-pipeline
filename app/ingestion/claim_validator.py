from collections.abc import Sequence
from difflib import SequenceMatcher
import re

from app.core.config import settings
from app.schemas.claims import RejectedClaim, RejectionReason, ValidationResult
from app.schemas.documents import DocumentChunk
from app.schemas.entities import (
    EntityType,
    ExtractedClaim,
    ExtractedEntity,
    ExtractionResult,
    PredicateType,
)

ALLOWED_CLAIM_ENDPOINTS: dict[PredicateType, frozenset[tuple[EntityType, EntityType]]] = {
    PredicateType.HAS_SKILL: frozenset({(EntityType.PERSON, EntityType.SKILL)}),
    PredicateType.BUILT: frozenset({(EntityType.PERSON, EntityType.PROJECT)}),
    PredicateType.USES_TECH: frozenset({(EntityType.PROJECT, EntityType.SKILL)}),
    PredicateType.WORKED_AT: frozenset({(EntityType.PERSON, EntityType.ORGANIZATION)}),
    PredicateType.HELD_ROLE: frozenset({(EntityType.PERSON, EntityType.ROLE)}),
    PredicateType.DELIVERED_FOR: frozenset({(EntityType.PROJECT, EntityType.ORGANIZATION)}),
    PredicateType.SPECIALIZES_IN: frozenset({
        (EntityType.PERSON, EntityType.DOMAIN),
        (EntityType.PROJECT, EntityType.DOMAIN),
    }),
}

_WHITESPACE_RE = re.compile(r"\s+")
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _normalize_for_match(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text).strip().strip("\"'`").lower()


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def is_evidence_grounded(
    evidence: str,
    chunk_content: str,
    fuzzy_threshold: float = 0.8,
) -> bool:
    """Verify that evidence text appears verbatim or near-verbatim within chunk_content."""
    norm_evidence = _normalize_for_match(evidence)
    norm_chunk = _normalize_for_match(chunk_content)
    if not norm_evidence or not norm_chunk:
        return False

    if norm_evidence in norm_chunk:
        return True

    evidence_tokens = _tokenize(norm_evidence)
    chunk_tokens = _tokenize(norm_chunk)
    if not evidence_tokens or not chunk_tokens:
        return False

    if len(evidence_tokens) == 1:
        return evidence_tokens[0] in chunk_tokens

    ev_len = len(evidence_tokens)
    window_size = max(ev_len + 2, int(ev_len * 1.4))
    if len(chunk_tokens) <= window_size:
        windows = [chunk_tokens]
    else:
        windows = [
            chunk_tokens[i : i + window_size]
            for i in range(len(chunk_tokens) - window_size + 1)
        ]

    for window in windows:
        matcher = SequenceMatcher(None, window, evidence_tokens)
        matched = sum(block.size for block in matcher.get_matching_blocks())
        if (matched / ev_len) >= fuzzy_threshold:
            return True

    return False


class ClaimValidator:
    """Validates extracted entities, relationship endpoints, and evidence grounding."""

    def __init__(
        self,
        min_confidence: float | None = None,
        evidence_fuzzy_threshold: float | None = None,
        require_entity_declarations: bool = True,
    ) -> None:
        self.min_confidence = (
            settings.min_claim_confidence
            if min_confidence is None
            else min_confidence
        )
        self.evidence_fuzzy_threshold = (
            settings.evidence_fuzzy_threshold
            if evidence_fuzzy_threshold is None
            else evidence_fuzzy_threshold
        )
        self.require_entity_declarations = require_entity_declarations

    def validate_chunk(
        self,
        chunk: DocumentChunk,
        extraction: ExtractionResult,
        candidate_anchor: str | None = None,
    ) -> ValidationResult:
        """Validate all entities and claims extracted from a single chunk."""
        valid_entities: list[ExtractedEntity] = []
        entity_index: set[tuple[str, EntityType]] = set()

        for entity in extraction.entities:
            clean_name = _WHITESPACE_RE.sub(" ", entity.name).strip()
            if not clean_name:
                continue
            key = (clean_name.lower(), entity.entity_type)
            if key not in entity_index:
                entity_index.add(key)
                valid_entities.append(
                    ExtractedEntity(name=clean_name, entity_type=entity.entity_type)
                )

        resolved_candidate = (extraction.candidate_name or candidate_anchor or "").strip()
        if resolved_candidate:
            anchor_key = (resolved_candidate.lower(), EntityType.PERSON)
            if anchor_key not in entity_index:
                entity_index.add(anchor_key)
                valid_entities.append(
                    ExtractedEntity(name=resolved_candidate, entity_type=EntityType.PERSON)
                )

        valid_claims: list[ExtractedClaim] = []
        rejected_claims: list[RejectedClaim] = []

        for claim in extraction.claims:
            reasons, detail = self._validate_claim(
                claim=claim,
                chunk_content=chunk.content,
                entity_index=entity_index,
            )
            if reasons:
                rejected_claims.append(
                    RejectedClaim(claim=claim, reasons=reasons, detail=detail)
                )
            else:
                valid_claims.append(claim)

        return ValidationResult(
            chunk_id=chunk.chunk_id,
            page_number=chunk.page_number,
            candidate_name=resolved_candidate or None,
            valid_entities=valid_entities,
            valid_claims=valid_claims,
            rejected_claims=rejected_claims,
        )

    def validate_document_chunks(
        self,
        extracted_chunks: Sequence[tuple[DocumentChunk, ExtractionResult]],
        candidate_hint: str | None = None,
    ) -> list[ValidationResult]:
        """Validate all extracted chunks for a resume sequentially."""
        active_candidate = candidate_hint
        results: list[ValidationResult] = []
        for chunk, extraction in extracted_chunks:
            if not active_candidate and extraction.candidate_name:
                active_candidate = extraction.candidate_name.strip()
            results.append(
                self.validate_chunk(
                    chunk=chunk,
                    extraction=extraction,
                    candidate_anchor=active_candidate,
                )
            )
        return results

    def _validate_claim(
        self,
        claim: ExtractedClaim,
        chunk_content: str,
        entity_index: set[tuple[str, EntityType]],
    ) -> tuple[list[RejectionReason], str]:
        reasons: list[RejectionReason] = []
        details: list[str] = []

        subj_name = _WHITESPACE_RE.sub(" ", claim.subject).strip()
        obj_name = _WHITESPACE_RE.sub(" ", claim.object).strip()

        if (
            subj_name.lower() == obj_name.lower()
            and claim.subject_type == claim.object_type
        ):
            reasons.append(RejectionReason.SELF_REFERENTIAL_CLAIM)
            details.append(f"Subject and object are identical: '{subj_name}'.")

        allowed_pairs = ALLOWED_CLAIM_ENDPOINTS.get(claim.predicate, frozenset())
        endpoint_pair = (claim.subject_type, claim.object_type)
        if endpoint_pair not in allowed_pairs:
            reasons.append(RejectionReason.INVALID_ENDPOINT_PAIR)
            details.append(
                f"Endpoint pair ({claim.subject_type.value}, {claim.predicate.value}, {claim.object_type.value}) is not permitted."
            )

        if self.require_entity_declarations:
            if (subj_name.lower(), claim.subject_type) not in entity_index:
                reasons.append(RejectionReason.MISSING_ENTITY_REFERENCE)
                details.append(
                    f"Subject '{subj_name}' ({claim.subject_type.value}) was not declared in entities."
                )
            if (obj_name.lower(), claim.object_type) not in entity_index:
                if RejectionReason.MISSING_ENTITY_REFERENCE not in reasons:
                    reasons.append(RejectionReason.MISSING_ENTITY_REFERENCE)
                details.append(
                    f"Object '{obj_name}' ({claim.object_type.value}) was not declared in entities."
                )

        if claim.confidence < self.min_confidence:
            reasons.append(RejectionReason.LOW_CONFIDENCE)
            details.append(
                f"Confidence {claim.confidence:.2f} is below minimum {self.min_confidence:.2f}."
            )

        if not is_evidence_grounded(
            evidence=claim.evidence,
            chunk_content=chunk_content,
            fuzzy_threshold=self.evidence_fuzzy_threshold,
        ):
            reasons.append(RejectionReason.UNGROUNDED_EVIDENCE)
            details.append("Claim evidence could not be grounded in source chunk text.")

        return reasons, " ".join(details)
