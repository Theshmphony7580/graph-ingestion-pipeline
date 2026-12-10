from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
import time

from langchain_core.documents import Document
import ladybug as lb

from app.core.config import settings
from app.db.ladybug import LadybugDatabase
from app.ingestion.chunker import Chunker
from app.ingestion.claim_validator import ClaimValidator
from app.ingestion.entity_extractor import EntityExtractor
from app.ingestion.graph_writer import GraphWriter
from app.ingestion.normalizer import Normalizer
from app.ingestion.pdf_extractor import PDFExtractor
from app.ingestion.validator import Validator
from app.schemas.claims import GraphWriteResult, NormalizedDocumentGraph, ValidationResult
from app.schemas.documents import (
    BatchIngestionError,
    BatchIngestionResult,
    ExtractedPage,
    PDFExtractionResult,
    PipelineRunResult,
    ProcessedFile,
)


class IngestionPipeline:
    """Orchestrates Steps 1-7: PDF validation, extraction, chunking, LLM extraction, validation, normalization, and graph persistence."""

    def __init__(
        self,
        validator: Validator | None = None,
        extractor: PDFExtractor | None = None,
        chunker: Chunker | None = None,
        entity_extractor: EntityExtractor | None = None,
        claim_validator: ClaimValidator | None = None,
        normalizer: Normalizer | None = None,
        database: LadybugDatabase | None = None,
    ) -> None:
        self.validator = validator or Validator()
        self.extractor = extractor or PDFExtractor()
        self.chunker = chunker or Chunker()
        self.entity_extractor = entity_extractor
        self.claim_validator = claim_validator or ClaimValidator()
        self.normalizer = normalizer or Normalizer()
        self.database = database

    @classmethod
    def from_settings(
        cls,
        database_path: str | Path | None = None,
    ) -> "IngestionPipeline":
        """Build an IngestionPipeline wired to LadybugDatabase from application settings."""
        db = LadybugDatabase(database_path or settings.graph_database_path)
        return cls(database=db)

    @contextmanager
    def _connection_scope(
        self,
        conn: lb.Connection | None = None,
    ) -> Iterator[lb.Connection]:
        if conn is not None:
            yield conn
            return

        db = self.database or LadybugDatabase(settings.graph_database_path)
        with db.connection(ensure_schema=True) as managed_conn:
            yield managed_conn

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

    def _build_pdf_result(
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

    def _process_validated_file(
        self,
        processed_file: ProcessedFile,
        active_chunker: Chunker,
    ) -> PDFExtractionResult:
        page_docs, chunk_docs, total_pages = self._run_extraction_and_chunking(
            processed_file=processed_file,
            active_chunker=active_chunker,
        )
        return self._build_pdf_result(
            processed_file=processed_file,
            page_docs=page_docs,
            chunk_docs=chunk_docs,
            total_pages=total_pages,
            active_chunker=active_chunker,
        )

    def process_bytes(
        self,
        content: bytes,
        filename: str,
        content_type: str | None = None,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> PDFExtractionResult:
        """Run Steps 1-3 (validate/save, extract text, chunk) from raw PDF bytes."""
        active_chunker = self._resolve_chunker(chunk_size, chunk_overlap)
        processed_file = self.validator.validate_and_save_bytes(
            content=content,
            filename=filename,
            content_type=content_type,
        )
        return self._process_validated_file(processed_file, active_chunker)

    def process_file(
        self,
        file_path: Path | str,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> PDFExtractionResult:
        """Run Steps 1-3 (validate/save, extract text, chunk) from a local PDF path."""
        active_chunker = self._resolve_chunker(chunk_size, chunk_overlap)
        processed_file = self.validator.validate_and_save_file(file_path=file_path)
        return self._process_validated_file(processed_file, active_chunker)

    def process_to_langchain_documents(
        self,
        file_path: Path | str,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> tuple[ProcessedFile, list[Document]]:
        """Run Steps 1-3 on a local PDF and return (ProcessedFile, LangChain Documents)."""
        active_chunker = self._resolve_chunker(chunk_size, chunk_overlap)
        processed_file = self.validator.validate_and_save_file(file_path=file_path)
        _, chunk_docs, _ = self._run_extraction_and_chunking(
            processed_file=processed_file,
            active_chunker=active_chunker,
        )
        return processed_file, chunk_docs

    def _run_knowledge_stages(
        self,
        extraction: PDFExtractionResult,
        source_key: str | None = None,
        candidate_hint: str | None = None,
    ) -> tuple[list[ValidationResult], NormalizedDocumentGraph, dict[str, float]]:
        active_extractor = self.entity_extractor or EntityExtractor()

        t_ext = time.perf_counter()
        raw_extractions = active_extractor.extract_document_chunks(
            chunks=extraction.chunks,
            candidate_hint=candidate_hint,
        )
        extraction_ms = round((time.perf_counter() - t_ext) * 1000, 3)

        t_val = time.perf_counter()
        validation_results = self.claim_validator.validate_document_chunks(
            extracted_chunks=raw_extractions,
            candidate_hint=candidate_hint,
        )
        validation_ms = round((time.perf_counter() - t_val) * 1000, 3)

        t_norm = time.perf_counter()
        resolved_source_key = source_key or extraction.file.doc_id
        normalized_graph = self.normalizer.normalize_document(
            doc_id=extraction.file.doc_id,
            source_key=resolved_source_key,
            validation_results=validation_results,
        )
        normalization_ms = round((time.perf_counter() - t_norm) * 1000, 3)

        return (
            validation_results,
            normalized_graph,
            {
                "extraction_ms": extraction_ms,
                "validation_ms": validation_ms,
                "normalization_ms": normalization_ms,
            },
        )

    def extract_validate_normalize(
        self,
        extraction: PDFExtractionResult,
        source_key: str | None = None,
        candidate_hint: str | None = None,
    ) -> tuple[list[ValidationResult], NormalizedDocumentGraph]:
        """Run Steps 4-6 (LLM extraction, validation, normalization) over PDF chunks."""
        validation_results, normalized_graph, _ = self._run_knowledge_stages(
            extraction=extraction,
            source_key=source_key,
            candidate_hint=candidate_hint,
        )
        return validation_results, normalized_graph

    def _check_existing_processed(
        self,
        doc_id: str,
        source_key: str | None,
        conn: lb.Connection | None,
    ) -> dict[str, object] | None:
        with self._connection_scope(conn) as active_conn:
            existing = GraphWriter(active_conn).get_document(doc_id)
        if existing is None or existing.get("status") != "processed":
            return None
        if source_key is not None and existing.get("source_key") != source_key:
            return None
        return existing

    def _execute_from_extraction(
        self,
        extraction: PDFExtractionResult,
        pdf_stage_ms: float,
        total_started: float,
        source_key: str | None = None,
        candidate_hint: str | None = None,
        persist: bool = True,
        conn: lb.Connection | None = None,
        replace_existing: bool = False,
        supersede_previous: bool = True,
        skip_if_already_processed: bool = True,
    ) -> PipelineRunResult:
        resolved_source_key = source_key or extraction.file.doc_id
        timings: dict[str, float] = {"file_and_chunk_ms": pdf_stage_ms}

        if persist and skip_if_already_processed and not replace_existing:
            existing = self._check_existing_processed(
                doc_id=extraction.file.doc_id,
                source_key=source_key,
                conn=conn,
            )
            if existing is not None:
                existing_source = str(existing.get("source_key") or resolved_source_key)
                existing_ver = int(existing.get("document_version") or 1)
                timings["total_ms"] = round((time.perf_counter() - total_started) * 1000, 3)
                return PipelineRunResult(
                    doc_id=extraction.file.doc_id,
                    source_key=existing_source,
                    status="skipped_duplicate",
                    extraction=extraction,
                    validation_results=[],
                    graph=NormalizedDocumentGraph(
                        doc_id=extraction.file.doc_id,
                        source_key=existing_source,
                    ),
                    write_result=GraphWriteResult(
                        doc_id=extraction.file.doc_id,
                        source_key=existing_source,
                        document_version=existing_ver,
                        status="processed",
                        skipped_duplicate=True,
                        duration_ms=0.0,
                    ),
                    stage_timings_ms=timings,
                )

        validation_results, graph, knowledge_timings = self._run_knowledge_stages(
            extraction=extraction,
            source_key=resolved_source_key,
            candidate_hint=candidate_hint,
        )
        timings.update(knowledge_timings)

        write_result: GraphWriteResult | None = None
        if persist:
            t_write = time.perf_counter()
            with self._connection_scope(conn) as active_conn:
                write_result = GraphWriter(active_conn).write_document_graph(
                    extraction=extraction,
                    graph=graph,
                    replace_existing=replace_existing,
                    supersede_previous=supersede_previous,
                )
            timings["graph_write_ms"] = round((time.perf_counter() - t_write) * 1000, 3)

        timings["total_ms"] = round((time.perf_counter() - total_started) * 1000, 3)
        status = (
            "skipped_duplicate"
            if (write_result is not None and write_result.skipped_duplicate)
            else "completed"
        )
        return PipelineRunResult(
            doc_id=extraction.file.doc_id,
            source_key=resolved_source_key,
            status=status,
            extraction=extraction,
            validation_results=validation_results,
            graph=graph,
            write_result=write_result,
            stage_timings_ms=timings,
        )

    def run_bytes(
        self,
        content: bytes,
        filename: str,
        content_type: str | None = None,
        source_key: str | None = None,
        candidate_hint: str | None = None,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        persist: bool = True,
        conn: lb.Connection | None = None,
        replace_existing: bool = False,
        supersede_previous: bool = True,
        skip_if_already_processed: bool = True,
    ) -> PipelineRunResult:
        """Run the complete end-to-end resume pipeline from uploaded PDF bytes."""
        total_started = time.perf_counter()
        t_pdf = time.perf_counter()
        extraction = self.process_bytes(
            content=content,
            filename=filename,
            content_type=content_type,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        pdf_stage_ms = round((time.perf_counter() - t_pdf) * 1000, 3)

        return self._execute_from_extraction(
            extraction=extraction,
            pdf_stage_ms=pdf_stage_ms,
            total_started=total_started,
            source_key=source_key,
            candidate_hint=candidate_hint,
            persist=persist,
            conn=conn,
            replace_existing=replace_existing,
            supersede_previous=supersede_previous,
            skip_if_already_processed=skip_if_already_processed,
        )

    def run_file(
        self,
        file_path: Path | str,
        source_key: str | None = None,
        candidate_hint: str | None = None,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        persist: bool = True,
        conn: lb.Connection | None = None,
        replace_existing: bool = False,
        supersede_previous: bool = True,
        skip_if_already_processed: bool = True,
    ) -> PipelineRunResult:
        """Run the complete end-to-end resume pipeline from a local PDF path."""
        total_started = time.perf_counter()
        t_pdf = time.perf_counter()
        extraction = self.process_file(
            file_path=file_path,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        pdf_stage_ms = round((time.perf_counter() - t_pdf) * 1000, 3)

        return self._execute_from_extraction(
            extraction=extraction,
            pdf_stage_ms=pdf_stage_ms,
            total_started=total_started,
            source_key=source_key,
            candidate_hint=candidate_hint,
            persist=persist,
            conn=conn,
            replace_existing=replace_existing,
            supersede_previous=supersede_previous,
            skip_if_already_processed=skip_if_already_processed,
        )

    def run_files(
        self,
        file_paths: Sequence[Path | str],
        source_keys: dict[str, str] | None = None,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        persist: bool = True,
        conn: lb.Connection | None = None,
        replace_existing: bool = False,
        supersede_previous: bool = True,
        skip_if_already_processed: bool = True,
        continue_on_error: bool = True,
    ) -> BatchIngestionResult:
        """Ingest a batch of resume PDFs, isolating per-file errors when continue_on_error=True."""
        started = time.perf_counter()
        results: list[PipelineRunResult] = []
        errors: list[BatchIngestionError] = []
        skipped_count = 0

        def _process_all(active_conn: lb.Connection | None) -> None:
            nonlocal skipped_count
            for raw_path in file_paths:
                path_str = str(raw_path)
                explicit_key = source_keys.get(path_str) if source_keys else None
                try:
                    run_res = self.run_file(
                        file_path=raw_path,
                        source_key=explicit_key,
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                        persist=persist,
                        conn=active_conn,
                        replace_existing=replace_existing,
                        supersede_previous=supersede_previous,
                        skip_if_already_processed=skip_if_already_processed,
                    )
                    results.append(run_res)
                    if run_res.status == "skipped_duplicate":
                        skipped_count += 1
                except Exception as exc:
                    if not continue_on_error:
                        raise
                    errors.append(
                        BatchIngestionError(
                            file_path=path_str,
                            error_type=type(exc).__name__,
                            detail=str(exc),
                        )
                    )

        if persist:
            with self._connection_scope(conn) as active_conn:
                _process_all(active_conn)
        else:
            _process_all(None)

        elapsed_ms = round((time.perf_counter() - started) * 1000, 3)
        return BatchIngestionResult(
            total=len(file_paths),
            succeeded=len(results) - skipped_count,
            skipped_duplicates=skipped_count,
            failed=len(errors),
            results=results,
            errors=errors,
            duration_ms=elapsed_ms,
        )

    def run_directory(
        self,
        directory: Path | str,
        pattern: str = "*.pdf",
        recursive: bool = False,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        persist: bool = True,
        conn: lb.Connection | None = None,
        replace_existing: bool = False,
        supersede_previous: bool = True,
        skip_if_already_processed: bool = True,
        continue_on_error: bool = True,
    ) -> BatchIngestionResult:
        """Discover matching PDFs in a directory and ingest them via run_files."""
        dir_path = Path(directory)
        if not dir_path.is_dir():
            raise FileNotFoundError(f"Directory not found: {dir_path}")

        iterator = dir_path.rglob(pattern) if recursive else dir_path.glob(pattern)
        files = sorted(p for p in iterator if p.is_file())
        return self.run_files(
            file_paths=files,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            persist=persist,
            conn=conn,
            replace_existing=replace_existing,
            supersede_previous=supersede_previous,
            skip_if_already_processed=skip_if_already_processed,
            continue_on_error=continue_on_error,
        )

    def ingest_resume_bytes(
        self,
        content: bytes,
        filename: str,
        content_type: str | None = None,
        source_key: str | None = None,
        candidate_hint: str | None = None,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> tuple[PDFExtractionResult, NormalizedDocumentGraph]:
        """Run Steps 1-6 end-to-end from uploaded PDF bytes without graph persistence."""
        result = self.run_bytes(
            content=content,
            filename=filename,
            content_type=content_type,
            source_key=source_key,
            candidate_hint=candidate_hint,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            persist=False,
        )
        return result.extraction, result.graph

    def ingest_resume_file(
        self,
        file_path: Path | str,
        source_key: str | None = None,
        candidate_hint: str | None = None,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> tuple[PDFExtractionResult, NormalizedDocumentGraph]:
        """Run Steps 1-6 end-to-end from a local PDF path without graph persistence."""
        result = self.run_file(
            file_path=file_path,
            source_key=source_key,
            candidate_hint=candidate_hint,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            persist=False,
        )
        return result.extraction, result.graph

    def ingest_and_write_bytes(
        self,
        conn: lb.Connection,
        content: bytes,
        filename: str,
        content_type: str | None = None,
        source_key: str | None = None,
        candidate_hint: str | None = None,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        replace_existing: bool = False,
        supersede_previous: bool = True,
    ) -> tuple[PDFExtractionResult, NormalizedDocumentGraph, GraphWriteResult]:
        """Run Steps 1-7 end-to-end from uploaded PDF bytes into LadybugDB."""
        result = self.run_bytes(
            content=content,
            filename=filename,
            content_type=content_type,
            source_key=source_key,
            candidate_hint=candidate_hint,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            persist=True,
            conn=conn,
            replace_existing=replace_existing,
            supersede_previous=supersede_previous,
        )
        assert result.write_result is not None
        return result.extraction, result.graph, result.write_result

    def ingest_and_write_file(
        self,
        conn: lb.Connection,
        file_path: Path | str,
        source_key: str | None = None,
        candidate_hint: str | None = None,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        replace_existing: bool = False,
        supersede_previous: bool = True,
    ) -> tuple[PDFExtractionResult, NormalizedDocumentGraph, GraphWriteResult]:
        """Run Steps 1-7 end-to-end from a local PDF path into LadybugDB."""
        result = self.run_file(
            file_path=file_path,
            source_key=source_key,
            candidate_hint=candidate_hint,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            persist=True,
            conn=conn,
            replace_existing=replace_existing,
            supersede_previous=supersede_previous,
        )
        assert result.write_result is not None
        return result.extraction, result.graph, result.write_result
