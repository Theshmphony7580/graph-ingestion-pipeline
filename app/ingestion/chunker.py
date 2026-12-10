from collections.abc import Sequence
from typing import Any

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import settings
from app.schemas.documents import DocumentChunk, ExtractedPage

DEFAULT_SEPARATORS: list[str] = ["\n\n", "\n", ". ", " ", ""]


class Chunker:
    """Splits page-level LangChain Documents into manageable overlapping chunks."""

    def __init__(
        self,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        separators: list[str] | None = None,
    ) -> None:
        self.chunk_size = settings.chunk_size if chunk_size is None else chunk_size
        self.chunk_overlap = (
            settings.chunk_overlap if chunk_overlap is None else chunk_overlap
        )

        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer.")
        if self.chunk_overlap < 0:
            raise ValueError("chunk_overlap must be zero or positive.")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be strictly less than chunk_size.")

        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=separators or DEFAULT_SEPARATORS,
            keep_separator="end",
            add_start_index=True,
        )

    def split_documents(
        self,
        documents: Sequence[Document],
        doc_id: str | None = None,
    ) -> list[Document]:
        """Split page-level Documents into chunk Documents while preserving page metadata."""
        non_empty = [doc for doc in documents if doc.page_content and doc.page_content.strip()]
        if not non_empty:
            return []

        split_docs = self._splitter.split_documents(non_empty)
        annotated: list[Document] = []

        for chunk_index, chunk_doc in enumerate(split_docs):
            metadata = dict(chunk_doc.metadata)
            resolved_doc_id = str(doc_id or metadata.get("doc_id") or "doc")
            chunk_id = f"{resolved_doc_id}-chunk-{chunk_index}"

            metadata["doc_id"] = resolved_doc_id
            metadata["chunk_index"] = chunk_index
            metadata["chunk_id"] = chunk_id
            if "page_number" not in metadata:
                metadata["page_number"] = 1

            annotated.append(
                Document(
                    id=chunk_id,
                    page_content=chunk_doc.page_content,
                    metadata=metadata,
                )
            )

        return annotated

    @staticmethod
    def to_schema_chunks(chunk_docs: Sequence[Document]) -> list[DocumentChunk]:
        """Convert split LangChain Documents into DocumentChunk Pydantic models."""
        chunks: list[DocumentChunk] = []
        for doc in chunk_docs:
            meta = dict(doc.metadata)
            start_idx = meta.get("start_index")
            chunks.append(
                DocumentChunk(
                    chunk_id=str(meta["chunk_id"]),
                    doc_id=str(meta["doc_id"]),
                    chunk_index=int(meta["chunk_index"]),
                    page_number=int(meta["page_number"]),
                    content=doc.page_content,
                    char_count=len(doc.page_content),
                    start_index=int(start_idx) if start_idx is not None else None,
                    metadata=meta,
                )
            )
        return chunks

    def chunk_documents(
        self,
        documents: Sequence[Document],
        doc_id: str | None = None,
    ) -> list[DocumentChunk]:
        """Split LangChain Documents and convert results to DocumentChunk schemas."""
        split_docs = self.split_documents(documents=documents, doc_id=doc_id)
        return self.to_schema_chunks(split_docs)

    def chunk_pages(
        self,
        pages: Sequence[ExtractedPage | dict[str, Any]],
        doc_id: str,
        base_metadata: dict[str, Any] | None = None,
    ) -> list[DocumentChunk]:
        """Convert extracted page objects or dicts into Documents and chunk them."""
        extra = dict(base_metadata) if base_metadata else {}
        page_docs: list[Document] = []

        for page in pages:
            if isinstance(page, ExtractedPage):
                page_number = page.page_number
                text = page.text
            else:
                page_number = int(page["page_number"])
                text = str(page["text"])

            if not text.strip():
                continue

            page_docs.append(
                Document(
                    page_content=text,
                    metadata={**extra, "doc_id": doc_id, "page_number": page_number},
                )
            )

        return self.chunk_documents(page_docs, doc_id=doc_id)
