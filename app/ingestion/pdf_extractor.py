from collections.abc import Iterator
from pathlib import Path
from typing import Any

from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document
from pypdf import PasswordType, PdfReader
from pypdf.errors import PyPdfError

from app.schemas.documents import ExtractedPage


class PDFExtractionError(RuntimeError):
    """Raised when text extraction from a PDF fails."""


def _clean_page_text(raw_text: str) -> str:
    """Normalize line endings and strip null bytes and outer whitespace."""
    return raw_text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n").strip()


class LangChainPDFLoader(BaseLoader):
    """LangChain BaseLoader that extracts PDF text page-by-page with 1-based page numbers."""

    def __init__(
        self,
        file_path: Path | str,
        extra_metadata: dict[str, Any] | None = None,
    ) -> None:
        self.file_path = Path(file_path)
        self.extra_metadata = dict(extra_metadata) if extra_metadata else {}
        self.total_pages: int = 0

    def lazy_load(self) -> Iterator[Document]:
        if not self.file_path.is_file():
            raise PDFExtractionError(f"PDF file not found: {self.file_path}")

        try:
            reader = PdfReader(str(self.file_path))
            if reader.is_encrypted and reader.decrypt("") == PasswordType.NOT_DECRYPTED:
                raise PDFExtractionError(
                    "Encrypted or password-protected PDFs cannot be extracted."
                )
            total_pages = len(reader.pages)
        except PDFExtractionError:
            raise
        except (PyPdfError, Exception) as exc:
            raise PDFExtractionError(f"Failed to read PDF '{self.file_path}': {exc}") from exc

        self.total_pages = total_pages

        for page_number, page in enumerate(reader.pages, start=1):
            cleaned_text = _clean_page_text(page.extract_text() or "")
            if not cleaned_text:
                continue

            metadata: dict[str, Any] = {
                "source": str(self.file_path),
                "filename": self.file_path.name,
                **self.extra_metadata,
                "page_number": page_number,
                "total_pages": total_pages,
            }
            yield Document(page_content=cleaned_text, metadata=metadata)


class PDFExtractor:
    """Extracts page-indexed text from PDF files into LangChain Documents and schemas."""

    def extract_with_stats(
        self,
        file_path: Path | str,
        metadata: dict[str, Any] | None = None,
    ) -> tuple[list[Document], int]:
        """Extract non-empty pages as LangChain Documents and return (documents, total_pages)."""
        loader = LangChainPDFLoader(file_path=file_path, extra_metadata=metadata)
        documents = loader.load()
        return documents, loader.total_pages

    def extract_documents(
        self,
        file_path: Path | str,
        metadata: dict[str, Any] | None = None,
    ) -> list[Document]:
        """Extract non-empty pages as LangChain Document objects with page_number metadata."""
        documents, _ = self.extract_with_stats(file_path=file_path, metadata=metadata)
        return documents

    def extract_pages(self, file_path: Path | str) -> list[ExtractedPage]:
        """Extract non-empty pages as ExtractedPage Pydantic models."""
        documents = self.extract_documents(file_path=file_path)
        return [
            ExtractedPage(
                page_number=int(doc.metadata["page_number"]),
                text=doc.page_content,
                char_count=len(doc.page_content),
            )
            for doc in documents
        ]


def extract_pdf_text(file_path: Path | str) -> list[dict[str, Any]]:
    """Extract PDF text as page-numbered dicts while preserving 1-based page numbers."""
    pages = PDFExtractor().extract_pages(file_path)
    return [
        {"page_number": page.page_number, "text": page.text}
        for page in pages
    ]
