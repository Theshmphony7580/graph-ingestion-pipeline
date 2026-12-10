from datetime import datetime, timezone
import hashlib
import io
import os
from pathlib import Path
import re
import tempfile

from pypdf import PasswordType, PdfReader
from pypdf.errors import PyPdfError

from app.core.config import settings
from app.schemas.documents import ProcessedFile

PDF_MAGIC_HEADER = b"%PDF-"
ALLOWED_PDF_CONTENT_TYPES = frozenset({
    "application/pdf",
    "application/x-pdf",
    "application/octet-stream",
})
_UNSAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


class PDFValidationError(ValueError):
    """Raised when an uploaded or local file fails PDF validation."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


def sanitize_pdf_filename(filename: str) -> str:
    """Strip directory components and unsafe characters from a PDF filename."""
    raw_name = Path(filename.replace("\\", "/")).name.strip()
    if not raw_name:
        raise PDFValidationError("Filename must not be empty.")

    sanitized = _UNSAFE_FILENAME_RE.sub("_", raw_name).lstrip(".")
    if not sanitized or not sanitized.lower().endswith(".pdf"):
        raise PDFValidationError("File must have a valid .pdf extension.")
    return sanitized


def calculate_sha256_bytes(content: bytes) -> str:
    """Return the lowercase SHA-256 hex digest for in-memory bytes."""
    return hashlib.sha256(content).hexdigest()


def calculate_sha256_file(file_path: Path, chunk_size: int = 65536) -> str:
    """Return the lowercase SHA-256 hex digest by streaming a file."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


class Validator:
    """Validates PDF files, computes SHA-256 digests, and persists originals."""

    def __init__(
        self,
        upload_dir: Path | str | None = None,
        max_size_bytes: int | None = None,
    ) -> None:
        self.upload_dir = Path(upload_dir or settings.upload_dir)
        self.max_size_bytes = (
            settings.max_upload_size_bytes
            if max_size_bytes is None
            else max_size_bytes
        )
        if self.max_size_bytes <= 0:
            raise ValueError("max_size_bytes must be a positive integer.")

    def validate_bytes(
        self,
        content: bytes,
        filename: str,
        content_type: str | None = None,
    ) -> tuple[str, int]:
        """Validate raw PDF bytes and return (sanitized_filename, page_count)."""
        safe_name = sanitize_pdf_filename(filename)

        if content_type:
            normalized_type = content_type.split(";", maxsplit=1)[0].strip().lower()
            if normalized_type and normalized_type not in ALLOWED_PDF_CONTENT_TYPES:
                raise PDFValidationError(
                    f"Unsupported content type '{normalized_type}'. Expected a PDF file.",
                    status_code=415,
                )

        size_bytes = len(content)
        if size_bytes == 0:
            raise PDFValidationError("PDF file is empty.")
        if size_bytes > self.max_size_bytes:
            raise PDFValidationError(
                f"PDF exceeds maximum allowed size of {self.max_size_bytes} bytes.",
                status_code=413,
            )

        if PDF_MAGIC_HEADER not in content[:1024]:
            raise PDFValidationError("File does not contain a valid PDF header.")

        try:
            reader = PdfReader(io.BytesIO(content))
            if reader.is_encrypted:
                decrypt_result = reader.decrypt("")
                if decrypt_result == PasswordType.NOT_DECRYPTED:
                    raise PDFValidationError(
                        "Encrypted or password-protected PDFs are not supported."
                    )
            page_count = len(reader.pages)
        except PDFValidationError:
            raise
        except (PyPdfError, Exception) as exc:
            raise PDFValidationError(f"Invalid or corrupted PDF file: {exc}") from exc

        if page_count == 0:
            raise PDFValidationError("PDF contains zero pages.")

        return safe_name, page_count

    def validate_and_save_bytes(
        self,
        content: bytes,
        filename: str,
        content_type: str | None = None,
    ) -> ProcessedFile:
        """Validate PDF bytes, compute SHA-256, and save the original file."""
        safe_name, page_count = self.validate_bytes(
            content=content,
            filename=filename,
            content_type=content_type,
        )
        sha256 = calculate_sha256_bytes(content)
        target_path, already_exists = self._persist_original(
            content=content,
            sha256=sha256,
            safe_filename=safe_name,
        )
        return ProcessedFile(
            doc_id=f"doc-{sha256[:16]}",
            filename=safe_name,
            sha256=sha256,
            size_bytes=len(content),
            storage_path=str(target_path),
            page_count=page_count,
            already_exists=already_exists,
            created_at=datetime.now(timezone.utc).isoformat(),
        )

    def validate_and_save_file(self, file_path: Path | str) -> ProcessedFile:
        """Validate a local PDF file on disk, hash it, and store a copy."""
        source = Path(file_path)
        if not source.is_file():
            raise PDFValidationError(f"PDF file not found: {source}", status_code=404)

        file_size = source.stat().st_size
        if file_size == 0:
            raise PDFValidationError("PDF file is empty.")
        if file_size > self.max_size_bytes:
            raise PDFValidationError(
                f"PDF exceeds maximum allowed size of {self.max_size_bytes} bytes.",
                status_code=413,
            )

        content = source.read_bytes()
        return self.validate_and_save_bytes(content=content, filename=source.name)

    def _persist_original(
        self,
        content: bytes,
        sha256: str,
        safe_filename: str,
    ) -> tuple[Path, bool]:
        """Atomically persist original PDF bytes under upload_dir."""
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        target_path = self.upload_dir / f"{sha256}_{safe_filename}"

        if target_path.exists() and calculate_sha256_file(target_path) == sha256:
            return target_path, True

        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{sha256[:12]}_",
            suffix=".tmp",
            dir=str(self.upload_dir),
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(content)
            os.replace(tmp_path, target_path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

        return target_path, False
