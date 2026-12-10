from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from langchain_core.runnables import RunnableLambda

from app.api.v1 import documents as documents_api
from app.api.v1 import graph as graph_api
from app.db.ladybug import LadybugDatabase
from app.graph.repository import GraphRepository
from app.ingestion.chunker import Chunker
from app.ingestion.entity_extractor import EntityExtractor
from app.ingestion.graph_writer import GraphWriter
from app.ingestion.pipeline import IngestionPipeline
from app.ingestion.validator import Validator
from app.main import app
from app.schemas.claims import NormalizedDocumentGraph
from app.schemas.entities import EntityType, ExtractedClaim, ExtractedEntity, ExtractionResult, PredicateType
from app.schemas.queries import AlignmentQueryRequest, SkillSearchRequest
from tests.test_pdf_extractor import _build_pdf_bytes


class _FakeLLM:
    def __init__(self, fn) -> None:
        self._fn = fn

    def with_structured_output(self, schema: type) -> RunnableLambda:
        return RunnableLambda(lambda prompt_val: self._fn(str(prompt_val)))


def _make_resume_extractor() -> EntityExtractor:
    def _resolve(prompt_text: str) -> ExtractionResult:
        if "OldTool" in prompt_text:
            return ExtractionResult(
                candidate_name="Alice",
                entities=[
                    ExtractedEntity(name="Alice", entity_type=EntityType.PERSON),
                    ExtractedEntity(name="Python", entity_type=EntityType.SKILL),
                    ExtractedEntity(name="Flask", entity_type=EntityType.SKILL),
                    ExtractedEntity(name="OldTool", entity_type=EntityType.PROJECT),
                ],
                claims=[
                    ExtractedClaim(
                        subject="Alice",
                        subject_type=EntityType.PERSON,
                        predicate=PredicateType.HAS_SKILL,
                        object="Python",
                        object_type=EntityType.SKILL,
                        evidence="Alice knows Python and Flask.",
                    ),
                    ExtractedClaim(
                        subject="Alice",
                        subject_type=EntityType.PERSON,
                        predicate=PredicateType.HAS_SKILL,
                        object="Flask",
                        object_type=EntityType.SKILL,
                        evidence="Alice knows Python and Flask.",
                    ),
                    ExtractedClaim(
                        subject="Alice",
                        subject_type=EntityType.PERSON,
                        predicate=PredicateType.BUILT,
                        object="OldTool",
                        object_type=EntityType.PROJECT,
                        evidence="Built OldTool with Flask.",
                    ),
                    ExtractedClaim(
                        subject="OldTool",
                        subject_type=EntityType.PROJECT,
                        predicate=PredicateType.USES_TECH,
                        object="Flask",
                        object_type=EntityType.SKILL,
                        evidence="Built OldTool with Flask.",
                    ),
                ],
            )
        if "NewTool" in prompt_text:
            return ExtractionResult(
                candidate_name="Alice",
                entities=[
                    ExtractedEntity(name="Alice", entity_type=EntityType.PERSON),
                    ExtractedEntity(name="Python", entity_type=EntityType.SKILL),
                    ExtractedEntity(name="FastAPI", entity_type=EntityType.SKILL),
                    ExtractedEntity(name="NewTool", entity_type=EntityType.PROJECT),
                ],
                claims=[
                    ExtractedClaim(
                        subject="Alice",
                        subject_type=EntityType.PERSON,
                        predicate=PredicateType.HAS_SKILL,
                        object="Python",
                        object_type=EntityType.SKILL,
                        evidence="Alice knows Python and FastAPI.",
                    ),
                    ExtractedClaim(
                        subject="Alice",
                        subject_type=EntityType.PERSON,
                        predicate=PredicateType.BUILT,
                        object="NewTool",
                        object_type=EntityType.PROJECT,
                        evidence="Built NewTool with FastAPI.",
                    ),
                    ExtractedClaim(
                        subject="NewTool",
                        subject_type=EntityType.PROJECT,
                        predicate=PredicateType.USES_TECH,
                        object="FastAPI",
                        object_type=EntityType.SKILL,
                        evidence="Built NewTool with FastAPI.",
                    ),
                ],
            )
        return ExtractionResult(
            candidate_name="Bob",
            entities=[
                ExtractedEntity(name="Bob", entity_type=EntityType.PERSON),
                ExtractedEntity(name="Python", entity_type=EntityType.SKILL),
            ],
            claims=[
                ExtractedClaim(
                    subject="Bob",
                    subject_type=EntityType.PERSON,
                    predicate=PredicateType.HAS_SKILL,
                    object="Python",
                    object_type=EntityType.SKILL,
                    evidence="Bob knows Python.",
                ),
            ],
        )

    return EntityExtractor(llm=_FakeLLM(_resolve))


class TestGraphWriter(unittest.TestCase):
    def test_empty_pdf_writes_cleanly_without_empty_unwind_error(self) -> None:
        blank_pdf = _build_pdf_bytes(["", ""])
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            pipeline = IngestionPipeline(
                validator=Validator(upload_dir=tmp_path / "uploads"),
                entity_extractor=_make_resume_extractor(),
            )
            extraction = pipeline.process_bytes(blank_pdf, filename="scanned.pdf")
            empty_graph = NormalizedDocumentGraph(
                doc_id=extraction.file.doc_id,
                source_key="cand-empty",
            )
            db = LadybugDatabase(":memory:")
            try:
                with db.connection(ensure_schema=True) as conn:
                    res = GraphWriter(conn).write_document_graph(extraction, empty_graph)
                    self.assertEqual(res.chunks_written, 0)
                    self.assertEqual(res.entities_written, 0)
                    self.assertEqual(res.claims_written, 0)
                    self.assertEqual(res.relationships_written, 0)
                    self.assertEqual(res.document_version, 1)
                    self.assertFalse(res.skipped_duplicate)
            finally:
                db.close()

    def test_version_superseding_replace_and_revert(self) -> None:
        v1_pdf = _build_pdf_bytes(["Alice knows Python and Flask.\nBuilt OldTool with Flask."])
        v2_pdf = _build_pdf_bytes(["Alice knows Python and FastAPI.\nBuilt NewTool with FastAPI."])

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            pipeline = IngestionPipeline(
                validator=Validator(upload_dir=tmp_path / "uploads"),
                entity_extractor=_make_resume_extractor(),
            )
            db = LadybugDatabase(tmp_path / "graph.lbdb")
            try:
                with db.connection(ensure_schema=True) as conn:
                    _, _, r1 = pipeline.ingest_and_write_bytes(
                        conn, v1_pdf, "alice_v1.pdf", source_key="cand-alice"
                    )
                    self.assertEqual(r1.document_version, 1)
                    self.assertEqual(r1.superseded_doc_ids, [])
                    self.assertGreater(r1.claims_written, 0)

                    # Ingest v2 under same source_key -> supersedes v1
                    _, _, r2 = pipeline.ingest_and_write_bytes(
                        conn, v2_pdf, "alice_v2.pdf", source_key="cand-alice"
                    )
                    self.assertEqual(r2.document_version, 2)
                    self.assertEqual(r2.superseded_doc_ids, [r1.doc_id])

                    repo = GraphRepository(conn)
                    self.assertEqual(
                        repo.find_candidates_by_skills(SkillSearchRequest(skills=["Flask"])),
                        [],
                    )
                    fastapi_hits = repo.find_candidates_by_skills(
                        SkillSearchRequest(skills=["FastAPI"])
                    )
                    self.assertEqual(len(fastapi_hits), 1)
                    self.assertEqual(fastapi_hits[0].candidate_name, "Alice")

                    projs = repo.get_candidate_projects()
                    self.assertEqual([p.project_name for p in projs], ["NewTool"])

                    # Re-ingesting v1 PDF restores it as v3 and supersedes v2
                    _, _, r3 = pipeline.ingest_and_write_bytes(
                        conn, v1_pdf, "alice_v1.pdf", source_key="cand-alice"
                    )
                    self.assertEqual(r3.document_version, 3)
                    self.assertEqual(r3.superseded_doc_ids, [r2.doc_id])
                    self.assertEqual(
                        len(repo.find_candidates_by_skills(SkillSearchRequest(skills=["Flask"]))),
                        1,
                    )

                    # Re-ingesting v1 with replace_existing=True and larger chunks purges old chunks
                    small_chunk_ext, small_graph, r_rep_1 = IngestionPipeline(
                        validator=Validator(upload_dir=tmp_path / "uploads"),
                        chunker=Chunker(chunk_size=35, chunk_overlap=5),
                        entity_extractor=_make_resume_extractor(),
                    ).ingest_and_write_bytes(
                        conn,
                        v2_pdf,
                        "alice_v2.pdf",
                        source_key="cand-alice",
                        replace_existing=True,
                    )
                    self.assertGreater(r_rep_1.chunks_written, 1)

                    _, _, r_rep_2 = IngestionPipeline(
                        validator=Validator(upload_dir=tmp_path / "uploads"),
                        chunker=Chunker(chunk_size=2000, chunk_overlap=100),
                        entity_extractor=_make_resume_extractor(),
                    ).ingest_and_write_bytes(
                        conn,
                        v2_pdf,
                        "alice_v2.pdf",
                        source_key="cand-alice",
                        replace_existing=True,
                    )
                    self.assertEqual(r_rep_2.chunks_written, 1)
                    self.assertEqual(r_rep_2.document_version, r_rep_1.document_version)
                    stored_chunks = conn.execute(
                        "MATCH (d:Document {doc_id: $id})-[:HAS_CHUNK]->(ch:Chunk) RETURN COUNT(ch) AS c",
                        parameters={"id": r_rep_2.doc_id},
                    ).rows_as_dict().get_all()
                    self.assertEqual(stored_chunks[0]["c"], 1)
            finally:
                db.close()

    def test_transaction_rollback_leaves_no_partial_nodes(self) -> None:
        v2_pdf = _build_pdf_bytes(["Alice knows Python and FastAPI.\nBuilt NewTool with FastAPI."])
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            pipeline = IngestionPipeline(
                validator=Validator(upload_dir=tmp_path / "uploads"),
                entity_extractor=_make_resume_extractor(),
            )
            ext, graph = pipeline.ingest_resume_bytes(
                v2_pdf, "alice_v2.pdf", source_key="cand-alice"
            )
            db = LadybugDatabase(":memory:")
            try:
                with db.connection(ensure_schema=True) as conn:
                    writer = GraphWriter(conn)
                    with patch.object(
                        writer,
                        "_batch_upsert_claims",
                        side_effect=RuntimeError("simulated write failure"),
                    ):
                        with self.assertRaises(RuntimeError):
                            writer.write_document_graph(ext, graph)

                    doc_count = conn.execute("MATCH (d:Document) RETURN COUNT(d) AS c").rows_as_dict().get_all()[0]["c"]
                    ent_count = conn.execute("MATCH (e:Entity) RETURN COUNT(e) AS c").rows_as_dict().get_all()[0]["c"]
                    self.assertEqual(doc_count, 0)
                    self.assertEqual(ent_count, 0)
            finally:
                db.close()

    def test_delete_document_prunes_orphans_but_preserves_shared_skills(self) -> None:
        alice_pdf = _build_pdf_bytes(["Alice knows Python and FastAPI.\nBuilt NewTool with FastAPI."])
        bob_pdf = _build_pdf_bytes(["Bob knows Python."])

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            pipeline = IngestionPipeline(
                validator=Validator(upload_dir=tmp_path / "uploads"),
                entity_extractor=_make_resume_extractor(),
            )
            db = LadybugDatabase(tmp_path / "graph.lbdb")
            try:
                with db.connection(ensure_schema=True) as conn:
                    _, _, r_alice = pipeline.ingest_and_write_bytes(
                        conn, alice_pdf, "alice.pdf", source_key="cand-alice"
                    )
                    _, _, r_bob = pipeline.ingest_and_write_bytes(
                        conn, bob_pdf, "bob.pdf", source_key="cand-bob"
                    )
                    writer = GraphWriter(conn)
                    del_res = writer.delete_document_graph(r_alice.doc_id)
                    self.assertTrue(del_res.deleted)
                    self.assertEqual(del_res.claims_deleted, r_alice.claims_written)
                    self.assertEqual(del_res.chunks_deleted, r_alice.chunks_written)
                    # Alice (PERSON), NewTool (PROJECT), FastAPI (SKILL) pruned; Python preserved
                    self.assertEqual(del_res.orphan_entities_deleted, 3)

                    remaining_entities = {
                        row["name"]
                        for row in conn.execute(
                            "MATCH (e:Entity) RETURN e.canonical_name AS name"
                        ).rows_as_dict().get_all()
                    }
                    self.assertEqual(remaining_entities, {"Bob", "Python"})

                    # Missing document deletion returns deleted=False
                    self.assertFalse(writer.delete_document_graph("doc-nonexistent").deleted)
                    self.assertTrue(r_bob.doc_id != r_alice.doc_id)
            finally:
                db.close()

    def test_ingest_and_delete_api_endpoints(self) -> None:
        v2_pdf = _build_pdf_bytes(["Alice knows Python and FastAPI.\nBuilt NewTool with FastAPI."])
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            db_path = tmp_path / "api_graph.lbdb"
            upload_dir = tmp_path / "uploads"
            db_handle = LadybugDatabase(db_path)

            app.dependency_overrides[documents_api.get_entity_extractor] = _make_resume_extractor
            try:
                with (
                    patch.object(documents_api.settings, "upload_dir", str(upload_dir)),
                    patch.object(documents_api.settings, "graph_database_path", str(db_path)),
                    patch.object(graph_api.settings, "graph_database_path", str(db_path)),
                ):
                    client = TestClient(app)
                    ingest_resp = client.post(
                        "/api/v1/documents/ingest?source_key=cand-alice",
                        files={"file": ("alice.pdf", v2_pdf, "application/pdf")},
                    )
                    self.assertEqual(ingest_resp.status_code, 200, ingest_resp.text)
                    payload = ingest_resp.json()
                    doc_id = payload["write_result"]["doc_id"]
                    self.assertEqual(payload["candidate_name"], "Alice")
                    self.assertEqual(payload["write_result"]["document_version"], 1)

                    align_resp = client.post(
                        "/api/v1/graph/align",
                        json={"required_skills": ["Python", "FastAPI"]},
                    )
                    self.assertEqual(align_resp.status_code, 200, align_resp.text)
                    self.assertEqual(len(align_resp.json()), 1)
                    self.assertEqual(align_resp.json()[0]["candidate_name"], "Alice")

                    del_resp = client.delete(f"/api/v1/documents/{doc_id}")
                    self.assertEqual(del_resp.status_code, 200, del_resp.text)
                    self.assertTrue(del_resp.json()["deleted"])

                    del_again = client.delete(f"/api/v1/documents/{doc_id}")
                    self.assertEqual(del_again.status_code, 404)

                    align_after = client.post(
                        "/api/v1/graph/align",
                        json={"required_skills": ["Python", "FastAPI"]},
                    )
                    self.assertEqual(align_after.status_code, 200)
                    self.assertEqual(align_after.json(), [])
            finally:
                app.dependency_overrides.clear()
                db_handle.close()


if __name__ == "__main__":
    unittest.main()
