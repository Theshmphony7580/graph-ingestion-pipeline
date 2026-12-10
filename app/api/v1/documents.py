from fastapi import APIRouter, File, HTTPException, Query, UploadFile

from app.core.config import settings
from app.ingestion.pdf_extractor import PDFExtractionError
from app.ingestion.pipeline import IngestionPipeline
from app.ingestion.validator import PDFValidationError
from app.schemas.documents import PDFExtractionResult

router = APIRouter(prefix="/documents", tags=["documents"])

_READ_CHUNK_BYTES = 65536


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
