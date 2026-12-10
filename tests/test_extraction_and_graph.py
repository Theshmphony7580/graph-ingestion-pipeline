from collections.abc import Callable
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from langchain_core.runnables import RunnableLambda

from app.api.v1 import graph as graph_api
from app.db.ladybug import LadybugDatabase
from app.graph.repository import GraphRepository
from app.ingestion.claim_validator import ClaimValidator
from app.ingestion.entity_extractor import EntityExtractor, create_chat_model
from app.ingestion.graph_writer import GraphWriter
from app.ingestion.normalizer import Normalizer
from app.ingestion.pipeline import IngestionPipeline
from app.ingestion.validator import Validator
from app.main import app
from app.schemas.claims import RejectionReason
from app.schemas.documents import DocumentChunk
from app.schemas.entities import EntityType, ExtractedClaim, ExtractedEntity, ExtractionResult, PredicateType
from app.schemas.queries import AlignmentQueryRequest, SkillSearchRequest
from tests.test_pdf_extractor import _build_pdf_bytes


class _FakeStructuredChatModel:
    """Minimal stand-in implementing LangChain's with_structured_output contract."""

    def __init__(self, resolver: Callable[[str], ExtractionResult]) -> None:
        self._resolver = resolver
        self.call_count = 0

    def with_structured_output(self, schema: type) -> RunnableLambda:
        def _invoke(prompt_value: object) -> ExtractionResult:
            self.call_count += 1
            text = str(prompt_value)
            return self._resolver(text)

        return RunnableLambda(_invoke)


def _make_chunk(
    content: str,
    chunk_id: str = "doc-1-chunk-0",
    page_number: int = 1,
    chunk_index: int = 0,
) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=chunk_id,
        doc_id="doc-1",
        chunk_index=chunk_index,
        page_number=page_number,
        content=content,
        char_count=len(content),
    )


class TestEntityExtractor(unittest.TestCase):
    def test_propagates_candidate_anchor_and_skips_empty_chunks(self) -> None:
        def _resolve(prompt_text: str) -> ExtractionResult:
            if "Page Number: 1" in prompt_text:
                return ExtractionResult(
                    candidate_name="Dr. Alice Sharma",
                    entities=[
                        ExtractedEntity(name="Dr. Alice Sharma", entity_type=EntityType.PERSON),
                        ExtractedEntity(name="Python", entity_type=EntityType.SKILL),
                    ],
                    claims=[
                        ExtractedClaim(
                            subject="Dr. Alice Sharma",
                            subject_type=EntityType.PERSON,
                            predicate=PredicateType.HAS_SKILL,
                            object="Python",
                            object_type=EntityType.SKILL,
                            evidence="5 years of Python experience",
                        )
                    ],
                )
            return ExtractionResult(
                candidate_name=None,
                entities=[
                    ExtractedEntity(name="Candidate", entity_type=EntityType.PERSON),
                    ExtractedEntity(name="GraphFlow", entity_type=EntityType.PROJECT),
                    ExtractedEntity(name="FastAPI", entity_type=EntityType.SKILL),
                ],
                claims=[
                    ExtractedClaim(
                        subject="I",
                        subject_type=EntityType.PERSON,
                        predicate=PredicateType.BUILT,
                        object="GraphFlow",
                        object_type=EntityType.PROJECT,
                        evidence="Built GraphFlow API with FastAPI",
                    ),
                    ExtractedClaim(
                        subject="GraphFlow",
                        subject_type=EntityType.PROJECT,
                        predicate=PredicateType.USES_TECH,
                        object="FastAPI",
                        object_type=EntityType.SKILL,
                        evidence="Built GraphFlow API with FastAPI",
                    ),
                ],
            )

        fake_llm = _FakeStructuredChatModel(_resolve)
        extractor = EntityExtractor(llm=fake_llm)

        chunks = [
            _make_chunk("Dr. Alice Sharma - 5 years of Python experience", "c0", 1, 0),
            _make_chunk("   ", "c-empty", 1, 1),
            _make_chunk("Built GraphFlow API with FastAPI.", "c1", 2, 2),
        ]

        results = extractor.extract_document_chunks(chunks)
        self.assertEqual(fake_llm.call_count, 2)
        self.assertEqual(results[1][1].claims, [])

        page2_res = results[2][1]
        self.assertEqual(page2_res.candidate_name, "Dr. Alice Sharma")
        self.assertEqual(page2_res.claims[0].subject, "Dr. Alice Sharma")
        self.assertTrue(
            any(
                e.entity_type == EntityType.PERSON and e.name == "Dr. Alice Sharma"
                for e in page2_res.entities
            )
        )

    def test_unsupported_provider_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            create_chat_model(provider="unknown_provider", model="x")


class TestClaimValidator(unittest.TestCase):
    def test_validates_endpoints_confidence_and_grounded_evidence(self) -> None:
        chunk = _make_chunk(
            "Alice built Graph-\nFlow using Python and FastAPI for Backend Engineering."
        )
        extraction = ExtractionResult(
            candidate_name="Alice",
            entities=[
                ExtractedEntity(name="Alice", entity_type=EntityType.PERSON),
                ExtractedEntity(name="GraphFlow", entity_type=EntityType.PROJECT),
                ExtractedEntity(name="Python", entity_type=EntityType.SKILL),
            ],
            claims=[
                ExtractedClaim(
                    subject="Alice",
                    subject_type=EntityType.PERSON,
                    predicate=PredicateType.BUILT,
                    object="GraphFlow",
                    object_type=EntityType.PROJECT,
                    evidence="Alice built GraphFlow using Python",
                    confidence=0.92,
                ),
                ExtractedClaim(
                    subject="Python",
                    subject_type=EntityType.SKILL,
                    predicate=PredicateType.BUILT,
                    object="GraphFlow",
                    object_type=EntityType.PROJECT,
                    evidence="Alice built GraphFlow",
                    confidence=0.9,
                ),
                ExtractedClaim(
                    subject="Alice",
                    subject_type=EntityType.PERSON,
                    predicate=PredicateType.HAS_SKILL,
                    object="FastAPI",
                    object_type=EntityType.SKILL,
                    evidence="using Python and FastAPI",
                    confidence=0.9,
                ),
                ExtractedClaim(
                    subject="Alice",
                    subject_type=EntityType.PERSON,
                    predicate=PredicateType.HAS_SKILL,
                    object="Python",
                    object_type=EntityType.SKILL,
                    evidence="Led 50 Kubernetes clusters at Google",
                    confidence=0.9,
                ),
                ExtractedClaim(
                    subject="Alice",
                    subject_type=EntityType.PERSON,
                    predicate=PredicateType.HAS_SKILL,
                    object="Python",
                    object_type=EntityType.SKILL,
                    evidence="using Python",
                    confidence=0.2,
                ),
                ExtractedClaim(
                    subject="Python",
                    subject_type=EntityType.SKILL,
                    predicate=PredicateType.HAS_SKILL,
                    object="Python",
                    object_type=EntityType.SKILL,
                    evidence="using Python",
                    confidence=0.9,
                ),
            ],
        )

        val = ClaimValidator(min_confidence=0.5).validate_chunk(chunk, extraction)
        self.assertEqual(len(val.valid_claims), 1)
        self.assertEqual(val.valid_claims[0].predicate, PredicateType.BUILT)
        self.assertEqual(len(val.rejected_claims), 5)

        reason_sets = [set(r.reasons) for r in val.rejected_claims]
        self.assertIn(RejectionReason.INVALID_ENDPOINT_PAIR, reason_sets[0])
        self.assertIn(RejectionReason.MISSING_ENTITY_REFERENCE, reason_sets[1])
        self.assertIn(RejectionReason.UNGROUNDED_EVIDENCE, reason_sets[2])
        self.assertIn(RejectionReason.LOW_CONFIDENCE, reason_sets[3])
        self.assertIn(RejectionReason.SELF_REFERENTIAL_CLAIM, reason_sets[4])


class TestNormalizer(unittest.TestCase):
    def test_aliases_and_id_scoping_across_candidates(self) -> None:
        norm = Normalizer()

        react1 = norm.normalize_entity("ReactJS", EntityType.SKILL)
        react2 = norm.normalize_entity("React.js", EntityType.SKILL)
        pg = norm.normalize_entity("Postgres", EntityType.SKILL)
        cpp = norm.normalize_entity("C++", EntityType.SKILL)

        self.assertEqual(react1.entity_id, react2.entity_id)
        self.assertEqual(react1.canonical_name, "React")
        self.assertEqual(react1.normalized_name, "react")
        self.assertEqual(pg.canonical_name, "PostgreSQL")
        self.assertEqual(pg.normalized_name, "postgresql")
        self.assertEqual(cpp.canonical_name, "C++")
        self.assertEqual(cpp.normalized_name, "cpp")

        rahul_1 = norm.normalize_entity("Dr. Rahul Sharma", EntityType.PERSON, scope_key="resume-1")
        rahul_2 = norm.normalize_entity("Rahul Sharma", EntityType.PERSON, scope_key="resume-2")
        rahul_1_repeat = norm.normalize_entity("Rahul Sharma", EntityType.PERSON, scope_key="resume-1")
        self.assertEqual(rahul_1.canonical_name, "Rahul Sharma")
        self.assertNotEqual(rahul_1.entity_id, rahul_2.entity_id)
        self.assertEqual(rahul_1.entity_id, rahul_1_repeat.entity_id)

        proj_1 = norm.normalize_entity("Chat App", EntityType.PROJECT, scope_key="resume-1")
        proj_2 = norm.normalize_entity("Chat App", EntityType.PROJECT, scope_key="resume-2")
        self.assertNotEqual(proj_1.entity_id, proj_2.entity_id)

        self.assertEqual(
            norm.normalize_skill_terms(["ReactJS", "react.js", "Postgres", "k8s"]),
            ["react", "postgresql", "kubernetes"],
        )


class TestEndToEndIngestionAndGraphQueries(unittest.TestCase):
    def _build_demo_extractor(self) -> EntityExtractor:
        def _resolve(prompt_text: str) -> ExtractionResult:
            if "GraphFlow" in prompt_text:
                return ExtractionResult(
                    entities=[
                        ExtractedEntity(name="GraphFlow", entity_type=EntityType.PROJECT),
                        ExtractedEntity(name="FastAPI", entity_type=EntityType.SKILL),
                        ExtractedEntity(name="LangChain", entity_type=EntityType.SKILL),
                        ExtractedEntity(name="Python", entity_type=EntityType.SKILL),
                        ExtractedEntity(name="RAG", entity_type=EntityType.DOMAIN),
                    ],
                    claims=[
                        ExtractedClaim(
                            subject="Candidate",
                            subject_type=EntityType.PERSON,
                            predicate=PredicateType.BUILT,
                            object="GraphFlow",
                            object_type=EntityType.PROJECT,
                            evidence="Built GraphFlow using Python, FastAPI, and LangChain for RAG.",
                        ),
                        ExtractedClaim(
                            subject="GraphFlow",
                            subject_type=EntityType.PROJECT,
                            predicate=PredicateType.USES_TECH,
                            object="Python",
                            object_type=EntityType.SKILL,
                            evidence="Built GraphFlow using Python, FastAPI, and LangChain for RAG.",
                        ),
                        ExtractedClaim(
                            subject="GraphFlow",
                            subject_type=EntityType.PROJECT,
                            predicate=PredicateType.USES_TECH,
                            object="FastAPI",
                            object_type=EntityType.SKILL,
                            evidence="Built GraphFlow using Python, FastAPI, and LangChain for RAG.",
                        ),
                        ExtractedClaim(
                            subject="GraphFlow",
                            subject_type=EntityType.PROJECT,
                            predicate=PredicateType.USES_TECH,
                            object="LangChain",
                            object_type=EntityType.SKILL,
                            evidence="Built GraphFlow using Python, FastAPI, and LangChain for RAG.",
                        ),
                        ExtractedClaim(
                            subject="GraphFlow",
                            subject_type=EntityType.PROJECT,
                            predicate=PredicateType.SPECIALIZES_IN,
                            object="RAG",
                            object_type=EntityType.DOMAIN,
                            evidence="Built GraphFlow using Python, FastAPI, and LangChain for RAG.",
                        ),
                    ],
                )
            if "Alice Sharma" in prompt_text:
                return ExtractionResult(
                    candidate_name="Alice Sharma",
                    entities=[
                        ExtractedEntity(name="Alice Sharma", entity_type=EntityType.PERSON),
                        ExtractedEntity(name="Python", entity_type=EntityType.SKILL),
                        ExtractedEntity(name="Postgres", entity_type=EntityType.SKILL),
                        ExtractedEntity(name="OpenAI", entity_type=EntityType.ORGANIZATION),
                        ExtractedEntity(name="Backend Engineer", entity_type=EntityType.ROLE),
                        ExtractedEntity(name="RAG", entity_type=EntityType.DOMAIN),
                    ],
                    claims=[
                        ExtractedClaim(
                            subject="Alice Sharma",
                            subject_type=EntityType.PERSON,
                            predicate=PredicateType.HAS_SKILL,
                            object="Python",
                            object_type=EntityType.SKILL,
                            evidence="Skills: Python and Postgres.",
                        ),
                        ExtractedClaim(
                            subject="Alice Sharma",
                            subject_type=EntityType.PERSON,
                            predicate=PredicateType.HAS_SKILL,
                            object="Postgres",
                            object_type=EntityType.SKILL,
                            evidence="Skills: Python and Postgres.",
                        ),
                        ExtractedClaim(
                            subject="Alice Sharma",
                            subject_type=EntityType.PERSON,
                            predicate=PredicateType.WORKED_AT,
                            object="OpenAI",
                            object_type=EntityType.ORGANIZATION,
                            evidence="Backend Engineer at OpenAI.",
                        ),
                        ExtractedClaim(
                            subject="Alice Sharma",
                            subject_type=EntityType.PERSON,
                            predicate=PredicateType.HELD_ROLE,
                            object="Backend Engineer",
                            object_type=EntityType.ROLE,
                            evidence="Backend Engineer at OpenAI.",
                        ),
                        ExtractedClaim(
                            subject="Alice Sharma",
                            subject_type=EntityType.PERSON,
                            predicate=PredicateType.SPECIALIZES_IN,
                            object="RAG",
                            object_type=EntityType.DOMAIN,
                            evidence="Focus on RAG.",
                        ),
                    ],
                )
            return ExtractionResult(
                candidate_name="Bob Patel",
                entities=[
                    ExtractedEntity(name="Bob Patel", entity_type=EntityType.PERSON),
                    ExtractedEntity(name="Python", entity_type=EntityType.SKILL),
                    ExtractedEntity(name="ReactJS", entity_type=EntityType.SKILL),
                    ExtractedEntity(name="Portfolio App", entity_type=EntityType.PROJECT),
                    ExtractedEntity(name="Frontend Engineering", entity_type=EntityType.DOMAIN),
                ],
                claims=[
                    ExtractedClaim(
                        subject="Bob Patel",
                        subject_type=EntityType.PERSON,
                        predicate=PredicateType.HAS_SKILL,
                        object="Python",
                        object_type=EntityType.SKILL,
                        evidence="Bob Patel knows Python and ReactJS.",
                    ),
                    ExtractedClaim(
                        subject="Bob Patel",
                        subject_type=EntityType.PERSON,
                        predicate=PredicateType.BUILT,
                        object="Portfolio App",
                        object_type=EntityType.PROJECT,
                        evidence="Built Portfolio App with ReactJS for Frontend Engineering.",
                    ),
                    ExtractedClaim(
                        subject="Portfolio App",
                        subject_type=EntityType.PROJECT,
                        predicate=PredicateType.USES_TECH,
                        object="ReactJS",
                        object_type=EntityType.SKILL,
                        evidence="Built Portfolio App with ReactJS for Frontend Engineering.",
                    ),
                    ExtractedClaim(
                        subject="Portfolio App",
                        subject_type=EntityType.PROJECT,
                        predicate=PredicateType.SPECIALIZES_IN,
                        object="Frontend Engineering",
                        object_type=EntityType.DOMAIN,
                        evidence="Built Portfolio App with ReactJS for Frontend Engineering.",
                    ),
                ],
            )

        return EntityExtractor(llm=_FakeStructuredChatModel(_resolve))

    def test_pipeline_writes_ladybug_and_supports_resume_queries_and_api(self) -> None:
        alice_pdf = _build_pdf_bytes([
            "Alice Sharma\nBackend Engineer at OpenAI.\nSkills: Python and Postgres.\nFocus on RAG.",
            "Built GraphFlow using Python, FastAPI, and LangChain for RAG.",
        ])
        bob_pdf = _build_pdf_bytes([
            "Bob Patel knows Python and ReactJS.\nBuilt Portfolio App with ReactJS for Frontend Engineering."
        ])

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            pipeline = IngestionPipeline(
                validator=Validator(upload_dir=tmp_path / "uploads"),
                entity_extractor=self._build_demo_extractor(),
            )

            alice_ext, alice_graph = pipeline.ingest_resume_bytes(
                alice_pdf, filename="alice.pdf", source_key="cand-alice"
            )
            bob_ext, bob_graph = pipeline.ingest_resume_bytes(
                bob_pdf, filename="bob.pdf", source_key="cand-bob"
            )

            self.assertEqual(alice_graph.candidate_name, "Alice Sharma")
            self.assertEqual(alice_graph.rejected_claims_count, 0)
            self.assertEqual(bob_graph.candidate_name, "Bob Patel")

            db_path = tmp_path / "graphflow.lbdb"
            db = LadybugDatabase(db_path)
            try:
                with db.connection(ensure_schema=True) as conn:
                    writer = GraphWriter(conn)
                    w_alice = writer.write_document_graph(alice_ext, alice_graph)
                    w_bob = writer.write_document_graph(bob_ext, bob_graph)
                    # Idempotent re-write should skip cleanly
                    w_dup = writer.write_document_graph(alice_ext, alice_graph)
                    self.assertFalse(w_alice.skipped_duplicate)
                    self.assertFalse(w_bob.skipped_duplicate)
                    self.assertTrue(w_dup.skipped_duplicate)

                    repo = GraphRepository(conn)

                    # 1. Skill Search (Python + FastAPI + LangChain + React.js alias)
                    skill_matches = repo.find_candidates_by_skills(
                        SkillSearchRequest(skills=["py", "FastAPI", "LangChain"])
                    )
                    self.assertEqual(len(skill_matches), 2)
                    self.assertEqual(skill_matches[0].candidate_name, "Alice Sharma")
                    self.assertEqual(
                        skill_matches[0].matched_skills,
                        ["FastAPI", "LangChain", "Python"],
                    )
                    self.assertEqual(
                        skill_matches[0].project_proven_skills,
                        ["FastAPI", "LangChain", "Python"],
                    )
                    self.assertTrue(
                        any(c.page_number == 2 for c in skill_matches[0].evidence)
                    )

                    # 2. Candidate Projects
                    alice_id = skill_matches[0].candidate_id
                    projects = repo.get_candidate_projects(candidate_id=alice_id)
                    self.assertEqual(len(projects), 1)
                    self.assertEqual(projects[0].project_name, "GraphFlow")
                    self.assertEqual(
                        projects[0].technologies, ["FastAPI", "LangChain", "Python"]
                    )
                    self.assertEqual(projects[0].domains, ["RAG"])

                    # 3. Candidate Alignment
                    aligned = repo.search_candidate_alignment(
                        AlignmentQueryRequest(
                            required_skills=["Python", "FastAPI", "LangChain"],
                            preferred_skills=["Postgres"],
                            target_domains=["RAG"],
                        )
                    )
                    self.assertEqual(aligned[0].candidate_name, "Alice Sharma")
                    self.assertEqual(aligned[0].alignment_score, 1.0)
                    self.assertEqual(aligned[0].missing_required_skills, [])
                    self.assertEqual(aligned[0].matched_preferred_skills, ["PostgreSQL"])
                    self.assertEqual(aligned[0].matched_domains, ["RAG"])

                    self.assertEqual(aligned[1].candidate_name, "Bob Patel")
                    self.assertEqual(
                        aligned[1].missing_required_skills, ["FastAPI", "LangChain"]
                    )

                    # 4. Candidate Profile
                    profile = repo.get_candidate_profile(alice_id)
                    self.assertIsNotNone(profile)
                    assert profile is not None
                    self.assertEqual(profile.organizations, ["OpenAI"])
                    self.assertEqual(profile.roles, ["Backend Engineer"])
                    self.assertIn("PostgreSQL", profile.skills)

                # 5. FastAPI full app router checks
                client = TestClient(app)
                with patch.object(graph_api.settings, "graph_database_path", str(db_path)):
                    health_resp = client.get("/api/v1/health")
                    self.assertEqual(health_resp.status_code, 200)
                    self.assertEqual(health_resp.json()["database"], "connected")

                    val_resp = client.post(
                        "/api/v1/entities/validate-and-normalize",
                        json={
                            "doc_id": "doc-test",
                            "source_key": "cand-test",
                            "chunk_id": "doc-test-chunk-0",
                            "page_number": 1,
                            "chunk_content": "Alice knows ReactJS and Postgres.",
                            "extraction": {
                                "candidate_name": "Alice",
                                "entities": [
                                    {"name": "Alice", "entity_type": "PERSON"},
                                    {"name": "ReactJS", "entity_type": "SKILL"},
                                ],
                                "claims": [
                                    {
                                        "subject": "Alice",
                                        "subject_type": "PERSON",
                                        "predicate": "HAS_SKILL",
                                        "object": "ReactJS",
                                        "object_type": "SKILL",
                                        "evidence": "Alice knows ReactJS",
                                        "confidence": 0.9,
                                    }
                                ],
                            },
                        },
                    )
                    self.assertEqual(val_resp.status_code, 200, val_resp.text)
                    val_json = val_resp.json()
                    self.assertEqual(
                        val_json["normalized"]["claims"][0]["object_name"], "React"
                    )

                    align_resp = client.post(
                        "/api/v1/graph/align",
                        json={
                            "required_skills": ["Python", "FastAPI"],
                            "target_domains": ["RAG"],
                        },
                    )
                    self.assertEqual(align_resp.status_code, 200, align_resp.text)
                    self.assertEqual(align_resp.json()[0]["candidate_name"], "Alice Sharma")

                    proj_resp = client.get("/api/v1/graph/projects")
                    self.assertEqual(proj_resp.status_code, 200)
                    self.assertEqual(len(proj_resp.json()), 2)

                    missing_prof = client.get("/api/v1/graph/candidates/person-does-not-exist")
                    self.assertEqual(missing_prof.status_code, 404)
            finally:
                db.close()


if __name__ == "__main__":
    unittest.main()
