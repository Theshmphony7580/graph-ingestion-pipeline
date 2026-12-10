from enum import Enum

from pydantic import BaseModel, Field


class Entity(BaseModel):
    id: str
    name: str


class EntityType(str, Enum):
    """Canonical entity types supported in the resume knowledge graph."""

    PERSON = "PERSON"
    SKILL = "SKILL"
    PROJECT = "PROJECT"
    ORGANIZATION = "ORGANIZATION"
    ROLE = "ROLE"
    DOMAIN = "DOMAIN"


class PredicateType(str, Enum):
    """Canonical claim predicates supported in the resume knowledge graph."""

    HAS_SKILL = "HAS_SKILL"
    BUILT = "BUILT"
    USES_TECH = "USES_TECH"
    WORKED_AT = "WORKED_AT"
    HELD_ROLE = "HELD_ROLE"
    DELIVERED_FOR = "DELIVERED_FOR"
    SPECIALIZES_IN = "SPECIALIZES_IN"


class ExtractedEntity(BaseModel):
    """Raw entity extracted from a resume chunk by the LLM."""

    name: str = Field(min_length=1)
    entity_type: EntityType


class ExtractedClaim(BaseModel):
    """Raw factual claim linking a subject entity to an object entity with evidence."""

    subject: str = Field(min_length=1)
    subject_type: EntityType
    predicate: PredicateType
    object: str = Field(min_length=1)
    object_type: EntityType
    evidence: str = Field(min_length=1)
    confidence: float = Field(default=0.85, ge=0.0, le=1.0)


class ExtractionResult(BaseModel):
    """Structured LLM extraction output for a single resume chunk."""

    candidate_name: str | None = Field(
        default=None,
        description="Full name of the resume candidate if identified in this chunk.",
    )
    entities: list[ExtractedEntity] = Field(default_factory=list)
    claims: list[ExtractedClaim] = Field(default_factory=list)


class NormalizedEntity(BaseModel):
    """Canonicalized entity with deterministic graph ID ready for storage."""

    entity_id: str
    canonical_name: str
    normalized_name: str
    entity_type: EntityType
    aliases: list[str] = Field(default_factory=list)
