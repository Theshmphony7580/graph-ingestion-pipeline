from fastapi import APIRouter
from pydantic import BaseModel, Field

from app.ingestion.claim_validator import ClaimValidator
from app.ingestion.normalizer import Normalizer
from app.schemas.claims import NormalizedChunkGraph, ValidationResult
from app.schemas.documents import DocumentChunk
from app.schemas.entities import ExtractionResult

router = APIRouter(prefix="/entities", tags=["entities"])


class ValidateNormalizeRequest(BaseModel):
    """Input payload to validate and normalize a chunk extraction result."""

    doc_id: str = Field(min_length=1)
    source_key: str = Field(min_length=1)
    chunk_id: str = Field(min_length=1)
    page_number: int = Field(ge=1)
    chunk_content: str = Field(min_length=1)
    candidate_anchor: str | None = None
    extraction: ExtractionResult


class ValidateNormalizeResponse(BaseModel):
    """Combined Step 5 validation and Step 6 normalization output."""

    validation: ValidationResult
    normalized: NormalizedChunkGraph


@router.post("/validate-and-normalize", response_model=ValidateNormalizeResponse)
def validate_and_normalize_chunk(
    payload: ValidateNormalizeRequest,
) -> ValidateNormalizeResponse:
    """Validate extracted entities/claims against chunk evidence and normalize IDs."""
    chunk = DocumentChunk(
        chunk_id=payload.chunk_id,
        doc_id=payload.doc_id,
        chunk_index=0,
        page_number=payload.page_number,
        content=payload.chunk_content,
        char_count=len(payload.chunk_content),
    )
    validation = ClaimValidator().validate_chunk(
        chunk=chunk,
        extraction=payload.extraction,
        candidate_anchor=payload.candidate_anchor,
    )
    normalized = Normalizer().normalize_validation_result(
        validation=validation,
        scope_key=payload.source_key,
    )
    return ValidateNormalizeResponse(validation=validation, normalized=normalized)
