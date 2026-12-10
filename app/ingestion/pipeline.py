from pathlib import Path

from langchain_core.documents import Document

from app.ingestion.chunker import Chunker
from app.ingestion.pdf_extractor import PDFExtractor
from app.ingestion.validator import Validator
from app.schemas.documents import ExtractedPage, PDFExtractionResult, ProcessedFile


class IngestionPipeline:
    """Orchestrates PDF validation/storage, page-preserving extraction, and chunking."""

    def __init__(
        self,
        validator: Validator | None = None,
        extractor: PDFExtractor | None = None,
        chunker: Chunker | None = None,
    ) -> None:
        self.validator = validator or Validator()
        self.extractor = extractor or PDFExtractor()
        self.chunker = chunker or Chunker()

    def _resolve_chunker(
        self,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> Chunker:
        if chunk_size is None and chunk_overlap is None:
            return self.chunker

        resolved_size = self.chunker.chunk_size if chunk_size is None else chunk_size
        if chunk_overlap is None:
            default_overlap = self.chunker.chunk_overlap
            resolved_overlap = (
                default_overlap
                if default_overlap < resolved_size
                else resolved_size // 5
            )
        else:
            resolved_overlap = chunk_overlap

        return Chunker(chunk_size=resolved_size, chunk_overlap=resolved_overlap)

    def _run_extraction_and_chunking(
        self,
        processed_file: ProcessedFile,
        active_chunker: Chunker,
    ) -> tuple[list[Document], list[Document], int]:
        page_docs, total_pages = self.extractor.extract_with_stats(
            file_path=processed_file.storage_path,
            metadata={
                "doc_id": processed_file.doc_id,
                "sha256": processed_file.sha256,
                "filename": processed_file.filename,
            },
        )
        chunk_docs = active_chunker.split_documents(
            documents=page_docs,
            doc_id=processed_file.doc_id,
        )
        return page_docs, chunk_docs, total_pages

    def _build_result(
        self,
        processed_file: ProcessedFile,
        page_docs: list[Document],
        chunk_docs: list[Document],
        total_pages: int,
        active_chunker: Chunker,
    ) -> PDFExtractionResult:
        pages = [
            ExtractedPage(
                page_number=int(doc.metadata["page_number"]),
                text=doc.page_content,
                char_count=len(doc.page_content),
            )
            for doc in page_docs
        ]
        chunks = Chunker.to_schema_chunks(chunk_docs)

        return PDFExtractionResult(
            file=processed_file,
            total_pages=total_pages,
            extracted_pages_count=len(pages),
            pages=pages,
            chunks_count=len(chunks),
            chunks=chunks,
            chunk_size=active_chunker.chunk_size,
            chunk_overlap=active_chunker.chunk_overlap,
        )

    def process_bytes(
        self,
        content: bytes,
        filename: str,
        content_type: str | None = None,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> PDFExtractionResult:
        """Run file processing, text extraction, and chunking from raw PDF bytes."""
        active_chunker = self._resolve_chunker(chunk_size, chunk_overlap)
        processed_file = self.validator.validate_and_save_bytes(
            content=content,
            filename=filename,
            content_type=content_type,
        )
        page_docs, chunk_docs, total_pages = self._run_extraction_and_chunking(
            processed_file=processed_file,
            active_chunker=active_chunker,
        )
        return self._build_result(
            processed_file=processed_file,
            page_docs=page_docs,
            chunk_docs=chunk_docs,
            total_pages=total_pages,
            active_chunker=active_chunker,
        )

    def process_file(
        self,
        file_path: Path | str,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> PDFExtractionResult:
        """Run file processing, text extraction, and chunking from a local PDF path."""
        active_chunker = self._resolve_chunker(chunk_size, chunk_overlap)
        processed_file = self.validator.validate_and_save_file(file_path=file_path)
        page_docs, chunk_docs, total_pages = self._run_extraction_and_chunking(
            processed_file=processed_file,
            active_chunker=active_chunker,
        )
        return self._build_result(
            processed_file=processed_file,
            page_docs=page_docs,
            chunk_docs=chunk_docs,
            total_pages=total_pages,
            active_chunker=active_chunker,
        )

    def process_to_langchain_documents(
        self,
        file_path: Path | str,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> tuple[ProcessedFile, list[Document]]:
        """Process a local PDF and return (ProcessedFile, chunked LangChain Documents)."""
        active_chunker = self._resolve_chunker(chunk_size, chunk_overlap)
        processed_file = self.validator.validate_and_save_file(file_path=file_path)
        _, chunk_docs, _ = self._run_extraction_and_chunking(
            processed_file=processed_file,
            active_chunker=active_chunker,
        )
        return processed_file, chunk_docs
