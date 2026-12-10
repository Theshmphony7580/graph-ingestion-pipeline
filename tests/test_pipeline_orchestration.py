from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from langchain_core.runnables import RunnableLambda

from app.api.v1 import documents as documents_api
from app.db.ladybug import LadybugDatabase
from app.graph.repository import GraphRepository
from app.ingestion.entity_extractor import EntityExtractor
from app.ingestion.pipeline import IngestionPipeline
from app.ingestion.validator import PDFValidationError, Validator
from app.main import app
from app.schemas.entities import EntityType, ExtractedClaim, ExtractedEntity, ExtractionResult, PredicateType
from app.schemas.queries import SkillSearchRequest
from tests.test_pdf_extractor import _build_pdf_bytes


class _CountingFakeLLM:
    def __init__(self) -> None:
        self.call_count = 0

    def with_structured_output(self, schema: type) -> RunnableLambda:
        def _invoke(prompt_val: object) -> ExtractionResult:
            self.call_count += 1
            text = str(prompt_val)
            if "Alice" in text:
                return ExtractionResult(
                    candidate_name="Alice",
                    entities=[
                        ExtractedEntity(name="Alice", entity_type=EntityType.PERSON),
                        ExtractedEntity(name="Python", entity_type=EntityType.SKILL),
                        ExtractedEntity(name="GraphFlow", entity_type=EntityType.PROJECT),
                    ],
                    claims=[
                        ExtractedClaim(
                            subject="Alice",
                            subject_type=EntityType.PERSON,
                            predicate=PredicateType.HAS_SKILL,
                            object="Python",
                            object_type=EntityType.SKILL,
                            evidence="Alice knows Python.",
                        ),
                        ExtractedClaim(
                            subject="Alice",
                            subject_type=EntityType.PERSON,
                            predicate=PredicateType.BUILT,
                            object="GraphFlow",
                            object_type=EntityType.PROJECT,
                            evidence="Built GraphFlow using Python.",
                        ),
                        ExtractedClaim(
                            subject="GraphFlow",
                            subject_type=EntityType.PROJECT,
                            predicate=PredicateType.USES_TECH,
                            object="Python",
                            object_type=EntityType.SKILL,
                            evidence="Built GraphFlow using Python.",
                        ),
                    ],
                )
            return ExtractionResult(
                candidate_name="Bob",
                entities=[
                    ExtractedEntity(name="Bob", entity_type=EntityType.PERSON),
                    ExtractedEntity(name="FastAPI", entity_type=EntityType.SKILL),
                ],
                claims=[
                    ExtractedClaim(
                        subject="Bob",
                        subject_type=EntityType.PERSON,
                        predicate=PredicateType.HAS_SKILL,
                        object="FastAPI",
                        object_type=EntityType.SKILL,
                        evidence="Bob knows FastAPI.",
                    ),
                ],
            )

        return RunnableLambda(_invoke)


class TestPipelineOrchestration(unittest.TestCase):
    def test_full_run_with_self_managed_db_timings_and_early_duplicate_skip(self) -> None:
        alice_pdf = _build_pdf_bytes(["Alice knows Python.\nBuilt GraphFlow using Python."])

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            db_path = tmp_path / "pipeline.lbdb"
            llm = _CountingFakeLLM()
            db = LadybugDatabase(db_path)

            pipeline = IngestionPipeline(
                validator=Validator(upload_dir=tmp_path / "uploads"),
                entity_extractor=EntityExtractor(llm=llm),
                database=db,
            )

            try:
                # 1. persist=False executes Steps 1-6 only without touching DB
                no_db_res = pipeline.run_bytes(
                    alice_pdf, filename="alice.pdf", persist=False
                )
                self.assertEqual(no_db_res.status, "completed")
                self.assertIsNone(no_db_res.write_result)
                self.assertEqual(llm.call_count, 1)
                self.assertIn("extraction_ms", no_db_res.stage_timings_ms)
                self.assertNotIn("graph_write_ms", no_db_res.stage_timings_ms)

                # 2. Full Steps 1-7 run using self-managed database connection
                full_res = pipeline.run_bytes(
                    alice_pdf, filename="alice.pdf", source_key="cand-alice"
                )
                self.assertEqual(full_res.status, "completed")
                self.assertIsNotNone(full_res.write_result)
                assert full_res.write_result is not None
                self.assertFalse(full_res.write_result.skipped_duplicate)
                self.assertEqual(llm.call_count, 2)
                for key in (
                    "file_and_chunk_ms",
                    "extraction_ms",
                    "validation_ms",
                    "normalization_ms",
                    "graph_write_ms",
                    "total_ms",
                ):
                    self.assertIn(key, full_res.stage_timings_ms)

                # 3. Duplicate upload short-circuits BEFORE Step 4 LLM call
                dup_res = pipeline.run_bytes(
                    alice_pdf, filename="alice.pdf", source_key="cand-alice"
                )
                self.assertEqual(dup_res.status, "skipped_duplicate")
                assert dup_res.write_result is not None
                self.assertTrue(dup_res.write_result.skipped_duplicate)
                self.assertEqual(llm.call_count, 2)

                # 4. replace_existing=True forces re-extraction and rewrite
                rep_res = pipeline.run_bytes(
                    alice_pdf,
                    filename="alice.pdf",
                    source_key="cand-alice",
                    replace_existing=True,
                )
                self.assertEqual(rep_res.status, "completed")
                self.assertEqual(llm.call_count, 3)

                with db.connection() as conn:
                    matches = GraphRepository(conn).find_candidates_by_skills(
                        SkillSearchRequest(skills=["Python"])
                    )
                    self.assertEqual(len(matches), 1)
                    self.assertEqual(matches[0].candidate_name, "Alice")

                configured = IngestionPipeline.from_settings(db_path)
                self.assertIsNotNone(configured.database)
                assert configured.database is not None
                self.assertEqual(configured.database.database_path, str(db_path))
            finally:
                db.close()

    def test_run_directory_batch_error_isolation_and_fail_fast(self) -> None:
        alice_pdf = _build_pdf_bytes(["Alice knows Python.\nBuilt GraphFlow using Python."])
        bob_pdf = _build_pdf_bytes(["Bob knows FastAPI."])

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            resume_dir = tmp_path / "resumes"
            resume_dir.mkdir()
            (resume_dir / "alice.pdf").write_bytes(alice_pdf)
            (resume_dir / "bob.pdf").write_bytes(bob_pdf)
            (resume_dir / "corrupt.pdf").write_bytes(b"%PDF-1.4\nbroken")
            (resume_dir / "notes.txt").write_text("ignored", encoding="utf-8")

            llm = _CountingFakeLLM()
            db = LadybugDatabase(tmp_path / "batch.lbdb")
            pipeline = IngestionPipeline(
                validator=Validator(upload_dir=tmp_path / "uploads"),
                entity_extractor=EntityExtractor(llm=llm),
                database=db,
            )

            try:
                batch_1 = pipeline.run_directory(resume_dir, continue_on_error=True)
                self.assertEqual(batch_1.total, 3)
                self.assertEqual(batch_1.succeeded, 2)
                self.assertEqual(batch_1.skipped_duplicates, 0)
                self.assertEqual(batch_1.failed, 1)
                self.assertEqual(batch_1.errors[0].error_type, "PDFValidationError")
                self.assertIn("corrupt.pdf", batch_1.errors[0].file_path)
                self.assertEqual(llm.call_count, 2)

                # Re-running skips both already-processed valid PDFs with 0 LLM calls
                batch_2 = pipeline.run_directory(resume_dir, continue_on_error=True)
                self.assertEqual(batch_2.succeeded, 0)
                self.assertEqual(batch_2.skipped_duplicates, 2)
                self.assertEqual(batch_2.failed, 1)
                self.assertEqual(llm.call_count, 2)

                with db.connection() as conn:
                    repo = GraphRepository(conn)
                    hits = repo.find_candidates_by_skills(
                        SkillSearchRequest(skills=["Python", "FastAPI"])
                    )
                    self.assertEqual({h.candidate_name for h in hits}, {"Alice", "Bob"})

                # continue_on_error=False raises on corrupt.pdf
                with self.assertRaises(PDFValidationError):
                    pipeline.run_files(
                        [resume_dir / "corrupt.pdf"],
                        continue_on_error=False,
                    )
            finally:
                db.close()

    def test_api_ingest_reports_timings_and_skips_duplicate_llm_call(self) -> None:
        alice_pdf = _build_pdf_bytes(["Alice knows Python.\nBuilt GraphFlow using Python."])
        llm = _CountingFakeLLM()

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            db_path = tmp_path / "api_pipe.lbdb"
            db_handle = LadybugDatabase(db_path)

            app.dependency_overrides[documents_api.get_entity_extractor] = (
                lambda: EntityExtractor(llm=llm)
            )
            try:
                with (
                    patch.object(documents_api.settings, "upload_dir", str(tmp_path / "uploads")),
                    patch.object(documents_api.settings, "graph_database_path", str(db_path)),
                ):
                    client = TestClient(app)
                    resp1 = client.post(
                        "/api/v1/documents/ingest?source_key=cand-alice",
                        files={"file": ("alice.pdf", alice_pdf, "application/pdf")},
                    )
                    self.assertEqual(resp1.status_code, 200, resp1.text)
                    body1 = resp1.json()
                    self.assertFalse(body1["skipped_duplicate"])
                    self.assertIn("total_ms", body1["stage_timings_ms"])
                    self.assertEqual(llm.call_count, 1)

                    resp2 = client.post(
                        "/api/v1/documents/ingest?source_key=cand-alice",
                        files={"file": ("alice.pdf", alice_pdf, "application/pdf")},
                    )
                    self.assertEqual(resp2.status_code, 200, resp2.text)
                    body2 = resp2.json()
                    self.assertTrue(body2["skipped_duplicate"])
                    self.assertTrue(body2["write_result"]["skipped_duplicate"])
                    self.assertEqual(llm.call_count, 1)
            finally:
                app.dependency_overrides.clear()
                db_handle.close()


if __name__ == "__main__":
    unittest.main()
