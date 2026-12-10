import logging
import math

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile
import ladybug as lb

from app.core.config import settings
from app.db.ladybug import get_db_connection
from app.graph.repository import GraphRepository
from app.ingestion.entity_extractor import EntityExtractor, LLMExtractionError, LLMRateLimitError
from app.ingestion.graph_writer import GraphWriter
from app.ingestion.pdf_extractor import PDFExtractionError
from app.ingestion.pipeline import IngestionPipeline
from app.ingestion.validator import PDFValidationError
from app.schemas.claims import GraphDeleteResult
from app.schemas.documents import DocumentIngestResponse, PDFExtractionResult, StoredDocumentRecord

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/documents", tags=["documents"])

_READ_CHUNK_BYTES = 65536


def get_entity_extractor() -> EntityExtractor:
    """Provide the EntityExtractor used during full resume ingestion."""
    return EntityExtractor()


async def _read_upload_with_limit(upload: UploadFile, max_bytes: int) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while data := await upload.read(_READ_CHUNK_BYTES):
        total += len(data)
        if total > max_bytes:
            raise PDFValidationError(
                f"PDF exceeds maximum allowed size of {max_bytes} bytes.",
                status_code=413,
            )
        chunks.append(data)
    return b"".join(chunks)


@router.get("", response_model=list[StoredDocumentRecord])
def list_documents(
    status: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    conn: lb.Connection = Depends(get_db_connection),
) -> list[StoredDocumentRecord]:
    """List ingested resume documents stored in LadybugDB."""
    return GraphRepository(conn).list_documents(status=status, limit=limit)


@router.post("/extract", response_model=PDFExtractionResult)
async def extract_document(
    file: UploadFile = File(...),
    chunk_size: int | None = Query(default=None, gt=0, le=20000),
    chunk_overlap: int | None = Query(default=None, ge=0, lt=20000),
) -> PDFExtractionResult:
    """Validate and save a PDF, extract page-numbered text, and split into chunks."""
    pipeline = IngestionPipeline()
    try:
        content = await _read_upload_with_limit(file, settings.max_upload_size_bytes)
        return pipeline.process_bytes(
            content=content,
            filename=file.filename or "",
            content_type=file.content_type,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    except PDFValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    except (PDFExtractionError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        await file.close()


@router.post("/ingest", response_model=DocumentIngestResponse)
async def ingest_document(
    file: UploadFile = File(...),
    source_key: str | None = Query(default=None),
    candidate_hint: str | None = Query(default=None),
    chunk_size: int | None = Query(default=None, gt=0, le=20000),
    chunk_overlap: int | None = Query(default=None, ge=0, lt=20000),
    replace_existing: bool = Query(default=False),
    supersede_previous: bool = Query(default=True),
    conn: lb.Connection = Depends(get_db_connection),
    extractor: EntityExtractor = Depends(get_entity_extractor),
) -> DocumentIngestResponse:
    """Run Steps 1-7 end-to-end: extract, chunk, extract entities, normalize, and write graph."""
    pipeline = IngestionPipeline(entity_extractor=extractor)
    try:
        content = await _read_upload_with_limit(file, settings.max_upload_size_bytes)
        run_result = pipeline.run_bytes(
            content=content,
            filename=file.filename or "",
            content_type=file.content_type,
            source_key=source_key,
            candidate_hint=candidate_hint,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            persist=True,
            conn=conn,
            replace_existing=replace_existing,
            supersede_previous=supersede_previous,
        )
        assert run_result.write_result is not None
        return DocumentIngestResponse(
            extraction=run_result.extraction,
            candidate_name=run_result.graph.candidate_name,
            entities_count=len(run_result.graph.entities),
            claims_count=len(run_result.graph.claims),
            rejected_claims_count=run_result.graph.rejected_claims_count,
            skipped_duplicate=run_result.status == "skipped_duplicate",
            stage_timings_ms=run_result.stage_timings_ms,
            write_result=run_result.write_result,
        )
    except PDFValidationError as exc:
        logger.warning("PDF validation failed for '%s': %s", file.filename, exc)
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    except (PDFExtractionError, ValueError) as exc:
        logger.warning("PDF processing failed for '%s': %s", file.filename, exc)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except LLMRateLimitError as exc:
        logger.error("Rate limit during ingest of '%s': %s", file.filename, exc)
        headers = (
            {"Retry-After": str(max(1, math.ceil(exc.retry_after_seconds)))}
            if exc.retry_after_seconds is not None
            else None
        )
        raise HTTPException(status_code=429, detail=str(exc), headers=headers) from exc
    except LLMExtractionError as exc:
        status = exc.status_code if 400 <= exc.status_code < 600 else 502
        logger.error("LLM extraction error (%s) for '%s': %s", status, file.filename, exc)
        raise HTTPException(status_code=status, detail=str(exc)) from exc
    except RuntimeError as exc:
        logger.error("Runtime configuration error for '%s': %s", file.filename, exc)
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    finally:
        await file.close()


@router.delete("/{doc_id}", response_model=GraphDeleteResult)
def delete_document(
    doc_id: str,
    cleanup_orphan_entities: bool = Query(default=True),
    conn: lb.Connection = Depends(get_db_connection),
) -> GraphDeleteResult:
    """Delete a resume document, its chunks/claims, and unreferenced entities from the graph."""
    result = GraphWriter(conn).delete_document_graph(
        doc_id=doc_id,
        cleanup_orphan_entities=cleanup_orphan_entities,
    )
    if not result.deleted:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
    return result
