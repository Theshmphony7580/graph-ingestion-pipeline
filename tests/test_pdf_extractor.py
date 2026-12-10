import hashlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from app.api.v1 import documents as documents_api
from app.ingestion.chunker import Chunker
from app.ingestion.pdf_extractor import LangChainPDFLoader, PDFExtractor, extract_pdf_text
from app.ingestion.pipeline import IngestionPipeline
from app.ingestion.validator import PDFValidationError, Validator


def _build_pdf_bytes(pages_text: list[str], password: str | None = None) -> bytes:
    """Create a valid PDF in memory with optional text per page."""
    writer = PdfWriter()
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    font_ref = writer._add_object(font)

    for text in pages_text:
        page = writer.add_blank_page(width=612, height=792)
        if text:
            page[NameObject("/Resources")] = DictionaryObject({
                NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref}),
            })
            lines = text.splitlines()
            ops = ["BT", "/F1 12 Tf", "72 720 Td"]
            for idx, line in enumerate(lines):
                escaped = (
                    line.replace("\\", "\\\\")
                    .replace("(", "\\(")
                    .replace(")", "\\)")
                )
                if idx > 0:
                    ops.append("0 -16 Td")
                ops.append(f"({escaped}) Tj")
            ops.append("ET")
            stream = DecodedStreamObject()
            stream.set_data("\n".join(ops).encode("latin-1"))
            page[NameObject("/Contents")] = writer._add_object(stream)

    if password is not None:
        writer.encrypt(password)

    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


class TestFileValidationAndStorage(unittest.TestCase):
    def test_valid_pdf_hashes_and_saves_original_idempotently(self) -> None:
        pdf_bytes = _build_pdf_bytes(["Page one text.", "Page two text."])
        expected_sha = hashlib.sha256(pdf_bytes).hexdigest()

        with tempfile.TemporaryDirectory() as tmp_dir:
            validator = Validator(upload_dir=tmp_dir)
            first = validator.validate_and_save_bytes(
                content=pdf_bytes,
                filename="../../reports/Annual Report.pdf",
                content_type="application/pdf",
            )

            saved_path = Path(first.storage_path)
            self.assertEqual(first.sha256, expected_sha)
            self.assertEqual(first.doc_id, f"doc-{expected_sha[:16]}")
            self.assertEqual(first.filename, "Annual_Report.pdf")
            self.assertEqual(first.page_count, 2)
            self.assertEqual(first.size_bytes, len(pdf_bytes))
            self.assertFalse(first.already_exists)
            self.assertTrue(saved_path.is_file())
            self.assertEqual(saved_path.parent, Path(tmp_dir))
            self.assertEqual(saved_path.read_bytes(), pdf_bytes)

            second = validator.validate_and_save_bytes(
                content=pdf_bytes,
                filename="Annual Report.pdf",
            )
            self.assertTrue(second.already_exists)
            self.assertEqual(second.storage_path, first.storage_path)

    def test_validate_and_save_file_copies_local_pdf(self) -> None:
        pdf_bytes = _build_pdf_bytes(["Local file text."])
        with tempfile.TemporaryDirectory() as tmp_dir:
            src_path = Path(tmp_dir) / "source.pdf"
            src_path.write_bytes(pdf_bytes)
            upload_dir = Path(tmp_dir) / "uploads"

            result = Validator(upload_dir=upload_dir).validate_and_save_file(src_path)
            self.assertEqual(result.filename, "source.pdf")
            self.assertEqual(Path(result.storage_path).read_bytes(), pdf_bytes)

    def test_rejects_invalid_pdfs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            validator = Validator(upload_dir=tmp_dir, max_size_bytes=2048)

            with self.assertRaises(PDFValidationError):
                validator.validate_and_save_bytes(b"", "empty.pdf")

            with self.assertRaises(PDFValidationError):
                validator.validate_and_save_bytes(b"%PDF-1.4\n", "notes.txt")

            with self.assertRaises(PDFValidationError) as ctx_mime:
                validator.validate_and_save_bytes(
                    _build_pdf_bytes(["ok"]), "doc.pdf", content_type="text/plain"
                )
            self.assertEqual(ctx_mime.exception.status_code, 415)

            with self.assertRaises(PDFValidationError):
                validator.validate_and_save_bytes(b"plain text content", "fake.pdf")

            with self.assertRaises(PDFValidationError):
                validator.validate_and_save_bytes(b"%PDF-1.4\ngarbage", "corrupt.pdf")

            encrypted_pdf = _build_pdf_bytes(["Secret"], password="pw123")
            with self.assertRaises(PDFValidationError):
                validator.validate_and_save_bytes(encrypted_pdf, "locked.pdf")

            zero_page_pdf = _build_pdf_bytes([])
            with self.assertRaises(PDFValidationError):
                validator.validate_and_save_bytes(zero_page_pdf, "zero.pdf")

            big_pdf = _build_pdf_bytes(["A" * 5000])
            with self.assertRaises(PDFValidationError) as ctx_size:
                validator.validate_and_save_bytes(big_pdf, "huge.pdf")
            self.assertEqual(ctx_size.exception.status_code, 413)


class TestPDFExtractionAndChunking(unittest.TestCase):
    def test_extracts_langchain_documents_preserving_page_numbers(self) -> None:
        pdf_bytes = _build_pdf_bytes([
            "First page content.",
            "",
            "Third page after a blank second page.",
        ])
        with tempfile.TemporaryDirectory() as tmp_dir:
            pdf_path = Path(tmp_dir) / "sample.pdf"
            pdf_path.write_bytes(pdf_bytes)

            loader = LangChainPDFLoader(pdf_path, extra_metadata={"doc_id": "doc-123"})
            docs = loader.load()
            self.assertEqual(loader.total_pages, 3)
            self.assertEqual(len(docs), 2)
            self.assertTrue(all(isinstance(d, Document) for d in docs))
            self.assertEqual(docs[0].metadata["page_number"], 1)
            self.assertEqual(docs[1].metadata["page_number"], 3)
            self.assertEqual(docs[1].metadata["doc_id"], "doc-123")
            self.assertIn("Third page", docs[1].page_content)

            legacy_pages = extract_pdf_text(pdf_path)
            self.assertEqual([p["page_number"] for p in legacy_pages], [1, 3])

            blank_pdf = Path(tmp_dir) / "blank.pdf"
            blank_pdf.write_bytes(_build_pdf_bytes(["", ""]))
            blank_docs, blank_total = PDFExtractor().extract_with_stats(blank_pdf)
            self.assertEqual(blank_docs, [])
            self.assertEqual(blank_total, 2)

    def test_chunk_pages_accepts_legacy_dicts(self) -> None:
        chunker = Chunker(chunk_size=50, chunk_overlap=10)
        chunks = chunker.chunk_pages(
            pages=[
                {"page_number": 4, "text": "Sentence one is long enough. Sentence two is also here."},
            ],
            doc_id="doc-pages",
        )
        self.assertGreaterEqual(len(chunks), 2)
        self.assertTrue(all(c.page_number == 4 for c in chunks))
        self.assertTrue(all(c.doc_id == "doc-pages" for c in chunks))

    def test_chunker_splits_long_pages_preserving_page_attribution(self) -> None:
        long_page_one = "\n\n".join(
            f"Paragraph {i} contains detailed information about graph ingestion."
            for i in range(1, 10)
        )
        page_two = "Short page two content stays intact."
        docs = [
            Document(page_content=long_page_one, metadata={"page_number": 1}),
            Document(page_content=page_two, metadata={"page_number": 2}),
        ]

        chunker = Chunker(chunk_size=140, chunk_overlap=20)
        chunks = chunker.chunk_documents(docs, doc_id="doc-abc")

        self.assertGreater(len(chunks), 2)
        self.assertEqual([c.chunk_index for c in chunks], list(range(len(chunks))))
        self.assertEqual(chunks[-1].page_number, 2)
        self.assertEqual(chunks[-1].content, page_two)
        for chunk in chunks[:-1]:
            self.assertEqual(chunk.page_number, 1)
            self.assertLessEqual(chunk.char_count, 140)
            self.assertEqual(chunk.chunk_id, f"doc-abc-chunk-{chunk.chunk_index}")
            self.assertIsNotNone(chunk.start_index)

    def test_chunker_rejects_invalid_sizes(self) -> None:
        with self.assertRaises(ValueError):
            Chunker(chunk_size=0, chunk_overlap=0)
        with self.assertRaises(ValueError):
            Chunker(chunk_size=100, chunk_overlap=-1)
        with self.assertRaises(ValueError):
            Chunker(chunk_size=100, chunk_overlap=100)


class TestPipelineAndAPI(unittest.TestCase):
    def test_end_to_end_pipeline_and_api_extract(self) -> None:
        page_1 = " ".join(["Alpha"] * 60)
        page_2 = " ".join(["Beta"] * 60)
        pdf_bytes = _build_pdf_bytes([page_1, page_2])
        expected_sha = hashlib.sha256(pdf_bytes).hexdigest()

        with tempfile.TemporaryDirectory() as tmp_dir:
            pipeline = IngestionPipeline(
                validator=Validator(upload_dir=tmp_dir),
                extractor=PDFExtractor(),
                chunker=Chunker(chunk_size=120, chunk_overlap=20),
            )
            result = pipeline.process_bytes(pdf_bytes, filename="multi.pdf")
            self.assertEqual(result.file.sha256, expected_sha)
            self.assertEqual(result.total_pages, 2)
            self.assertEqual(result.extracted_pages_count, 2)
            self.assertGreater(result.chunks_count, 2)
            self.assertEqual({c.page_number for c in result.chunks}, {1, 2})

            processed_file, lc_docs = pipeline.process_to_langchain_documents(
                result.file.storage_path
            )
            self.assertEqual(processed_file.sha256, expected_sha)
            self.assertTrue(all(isinstance(d, Document) for d in lc_docs))

            api_upload_dir = Path(tmp_dir) / "api_uploads"
            test_app = FastAPI()
            test_app.include_router(documents_api.router, prefix="/api/v1")
            client = TestClient(test_app)

            with patch.object(documents_api.settings, "upload_dir", str(api_upload_dir)):
                resp = client.post(
                    "/api/v1/documents/extract?chunk_size=100&chunk_overlap=15",
                    files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
                )
                self.assertEqual(resp.status_code, 200, resp.text)
                payload = resp.json()
                self.assertEqual(payload["file"]["sha256"], expected_sha)
                self.assertEqual(payload["total_pages"], 2)
                self.assertEqual(payload["chunk_size"], 100)
                self.assertEqual(payload["chunk_overlap"], 15)
                self.assertGreater(payload["chunks_count"], 2)
                self.assertTrue(Path(payload["file"]["storage_path"]).is_file())

                bad_resp = client.post(
                    "/api/v1/documents/extract",
                    files={"file": ("bad.pdf", b"not a pdf", "application/pdf")},
                )
                self.assertEqual(bad_resp.status_code, 400)

                bad_chunk_resp = client.post(
                    "/api/v1/documents/extract?chunk_size=50&chunk_overlap=50",
                    files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
                )
                self.assertEqual(bad_chunk_resp.status_code, 422)

                override_size_only = client.post(
                    "/api/v1/documents/extract?chunk_size=100",
                    files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
                )
                self.assertEqual(override_size_only.status_code, 200)
                self.assertEqual(override_size_only.json()["chunk_overlap"], 20)

                with patch.object(documents_api.settings, "max_upload_size_bytes", 100):
                    oversized_resp = client.post(
                        "/api/v1/documents/extract",
                        files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
                    )
                    self.assertEqual(oversized_resp.status_code, 413)


if __name__ == "__main__":
    unittest.main()
