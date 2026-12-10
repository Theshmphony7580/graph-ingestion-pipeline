from typing import Any

from pydantic import BaseModel, Field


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
