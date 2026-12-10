from typing import Any, Literal

from pydantic import BaseModel, Field

from app.schemas.claims import GraphWriteResult, NormalizedDocumentGraph, ValidationResult


class Document(BaseModel):
    id: str
    title: str


class ProcessedFile(BaseModel):
    """Metadata for a validated, hashed, and persisted PDF file."""

    doc_id: str
    filename: str
    sha256: str
    size_bytes: int = Field(ge=1)
    storage_path: str
    page_count: int = Field(ge=1)
    already_exists: bool = False
    created_at: str


class ExtractedPage(BaseModel):
    """Extracted text content for a single PDF page (1-indexed)."""

    page_number: int = Field(ge=1)
    text: str
    char_count: int = Field(ge=0)


class DocumentChunk(BaseModel):
    """A manageable text chunk derived from an extracted PDF page."""

    chunk_id: str
    doc_id: str
    chunk_index: int = Field(ge=0)
    page_number: int = Field(ge=1)
    content: str
    char_count: int = Field(ge=0)
    start_index: int | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class PDFExtractionResult(BaseModel):
    """Complete result across file processing, text extraction, and chunking."""

    file: ProcessedFile
    total_pages: int = Field(ge=1)
    extracted_pages_count: int = Field(ge=0)
    pages: list[ExtractedPage]
    chunks_count: int = Field(ge=0)
    chunks: list[DocumentChunk]
    chunk_size: int = Field(gt=0)
    chunk_overlap: int = Field(ge=0)


class DocumentIngestResponse(BaseModel):
    """End-to-end Steps 1-7 resume ingestion and graph persistence response."""

    extraction: PDFExtractionResult
    candidate_name: str | None = None
    entities_count: int = Field(ge=0)
    claims_count: int = Field(ge=0)
    rejected_claims_count: int = Field(default=0, ge=0)
    skipped_duplicate: bool = False
    stage_timings_ms: dict[str, float] = Field(default_factory=dict)
    write_result: GraphWriteResult


class PipelineRunResult(BaseModel):
    """Complete output and stage metrics from one full IngestionPipeline execution."""

    doc_id: str
    source_key: str
    status: Literal["completed", "skipped_duplicate"]
    extraction: PDFExtractionResult
    validation_results: list[ValidationResult] = Field(default_factory=list)
    graph: NormalizedDocumentGraph
    write_result: GraphWriteResult | None = None
    stage_timings_ms: dict[str, float] = Field(default_factory=dict)


class BatchIngestionError(BaseModel):
    """Error details for one file that failed during batch resume ingestion."""

    file_path: str
    error_type: str
    detail: str


class BatchIngestionResult(BaseModel):
    """Aggregated summary across a multi-resume batch ingestion run."""

    total: int = Field(ge=0)
    succeeded: int = Field(ge=0)
    skipped_duplicates: int = Field(ge=0)
    failed: int = Field(ge=0)
    results: list[PipelineRunResult] = Field(default_factory=list)
    errors: list[BatchIngestionError] = Field(default_factory=list)
    duration_ms: float = Field(default=0.0, ge=0.0)


class StoredDocumentRecord(BaseModel):
    """Document metadata stored in LadybugDB."""

    doc_id: str
    source_key: str
    filename: str
    sha256: str
    document_version: int = Field(ge=1)
    status: str
    created_at: str
