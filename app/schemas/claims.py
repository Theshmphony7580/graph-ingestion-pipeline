from enum import Enum

from pydantic import BaseModel, Field

from app.schemas.entities import EntityType, ExtractedClaim, ExtractedEntity, NormalizedEntity, PredicateType


class Claim(BaseModel):
    id: str
    text: str


class ClaimValidationStatus(str, Enum):
    """Lifecycle status of an extracted claim after validation."""

    VALID = "valid"
    REJECTED = "rejected"
    SUPERSEDED = "superseded"


class RejectionReason(str, Enum):
    """Machine-readable reason why an extracted claim failed validation."""

    INVALID_ENTITY_TYPE = "invalid_entity_type"
    MISSING_ENTITY_REFERENCE = "missing_entity_reference"
    INVALID_ENDPOINT_PAIR = "invalid_endpoint_pair"
    SELF_REFERENTIAL_CLAIM = "self_referential_claim"
    UNGROUNDED_EVIDENCE = "ungrounded_evidence"
    LOW_CONFIDENCE = "low_confidence"


class RejectedClaim(BaseModel):
    """A claim rejected during Step 5 validation along with diagnostics."""

    claim: ExtractedClaim
    reasons: list[RejectionReason]
    detail: str


class ValidationResult(BaseModel):
    """Step 5 validation outcome for a single chunk's ExtractionResult."""

    chunk_id: str
    page_number: int = Field(ge=1)
    candidate_name: str | None = None
    valid_entities: list[ExtractedEntity] = Field(default_factory=list)
    valid_claims: list[ExtractedClaim] = Field(default_factory=list)
    rejected_claims: list[RejectedClaim] = Field(default_factory=list)


class NormalizedClaim(BaseModel):
    """Canonicalized, evidence-backed claim with stable graph IDs."""

    claim_id: str
    chunk_id: str
    page_number: int = Field(ge=1)
    subject_id: str
    subject_name: str
    subject_type: EntityType
    predicate: PredicateType
    object_id: str
    object_name: str
    object_type: EntityType
    confidence: float = Field(ge=0.0, le=1.0)
    evidence_text: str
    extractor_version: str
    validation_status: ClaimValidationStatus = ClaimValidationStatus.VALID


class NormalizedChunkGraph(BaseModel):
    """Normalized entities and claims anchored to one source chunk."""

    chunk_id: str
    page_number: int = Field(ge=1)
    entities: list[NormalizedEntity] = Field(default_factory=list)
    claims: list[NormalizedClaim] = Field(default_factory=list)


class NormalizedDocumentGraph(BaseModel):
    """Deduplicated normalized graph payload across all chunks of a resume."""

    doc_id: str
    source_key: str
    candidate_name: str | None = None
    entities: list[NormalizedEntity] = Field(default_factory=list)
    claims: list[NormalizedClaim] = Field(default_factory=list)
    chunk_graphs: list[NormalizedChunkGraph] = Field(default_factory=list)
    rejected_claims_count: int = Field(default=0, ge=0)
    rejected_claims: list[RejectedClaim] = Field(default_factory=list)


class GraphWriteResult(BaseModel):
    """Summary returned by GraphWriter after writing a normalized resume graph."""

    doc_id: str
    source_key: str
    document_version: int = Field(ge=1)
    status: str
    skipped_duplicate: bool = False
    superseded_doc_ids: list[str] = Field(default_factory=list)
    chunks_written: int = Field(default=0, ge=0)
    entities_written: int = Field(default=0, ge=0)
    claims_written: int = Field(default=0, ge=0)
    relationships_written: int = Field(default=0, ge=0)
    duration_ms: float = Field(default=0.0, ge=0.0)


class GraphDeleteResult(BaseModel):
    """Summary returned after deleting a document subgraph and orphan entities."""

    doc_id: str
    deleted: bool
    claims_deleted: int = Field(default=0, ge=0)
    chunks_deleted: int = Field(default=0, ge=0)
    orphan_entities_deleted: int = Field(default=0, ge=0)
