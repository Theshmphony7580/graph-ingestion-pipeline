from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.api.v1 import documents as documents_api
from app.core import config as app_config
from app.db.ladybug import get_db_connection
from app.main import app
from tests.test_graph_writer import _make_resume_extractor
from tests.test_pdf_extractor import _build_pdf_bytes


class TestFastAPILadybugConnection(unittest.TestCase):
    def test_lifespan_initializes_and_closes_ladybug_and_serves_stats_and_docs(self) -> None:
        v1_pdf = _build_pdf_bytes(["Alice knows Python and Flask.\nBuilt OldTool with Flask."])
        v2_pdf = _build_pdf_bytes(["Alice knows Python and FastAPI.\nBuilt NewTool with FastAPI."])

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            db_path = tmp_path / "lifespan.lbdb"
            upload_dir = tmp_path / "uploads"

            app.dependency_overrides[documents_api.get_entity_extractor] = _make_resume_extractor
            try:
                with (
                    patch.object(app_config.settings, "graph_database_path", str(db_path)),
                    patch.object(app_config.settings, "upload_dir", str(upload_dir)),
                ):
                    with TestClient(app) as client:
                        self.assertIsNotNone(getattr(app.state, "db", None))
                        self.assertEqual(app.state.db.database_path, str(db_path))

                        health = client.get("/api/v1/health")
                        self.assertEqual(health.status_code, 200, health.text)
                        self.assertEqual(
                            health.json(),
                            {
                                "status": "ok",
                                "database": "connected",
                                "database_path": str(db_path),
                            },
                        )

                        empty_stats = client.get("/api/v1/graph/stats")
                        self.assertEqual(empty_stats.status_code, 200)
                        self.assertEqual(empty_stats.json()["documents"], 0)
                        self.assertEqual(client.get("/api/v1/documents").json(), [])

                        r1 = client.post(
                            "/api/v1/documents/ingest?source_key=cand-alice",
                            files={"file": ("alice_v1.pdf", v1_pdf, "application/pdf")},
                        )
                        self.assertEqual(r1.status_code, 200, r1.text)

                        r2 = client.post(
                            "/api/v1/documents/ingest?source_key=cand-alice",
                            files={"file": ("alice_v2.pdf", v2_pdf, "application/pdf")},
                        )
                        self.assertEqual(r2.status_code, 200, r2.text)

                        all_docs = client.get("/api/v1/documents")
                        self.assertEqual(all_docs.status_code, 200)
                        docs_json = all_docs.json()
                        self.assertEqual(len(docs_json), 2)
                        self.assertEqual(
                            {d["status"] for d in docs_json},
                            {"processed", "superseded"},
                        )

                        active_docs = client.get("/api/v1/documents?status=processed")
                        self.assertEqual(len(active_docs.json()), 1)
                        self.assertEqual(active_docs.json()[0]["document_version"], 2)

                        stats = client.get("/api/v1/graph/stats").json()
                        self.assertEqual(stats["documents"], 2)
                        self.assertEqual(stats["active_documents"], 1)
                        self.assertGreater(stats["claims"], stats["valid_claims"])

                    # Exiting TestClient context triggers lifespan shutdown and closes DB
                    self.assertIsNone(getattr(app.state, "db", None))
            finally:
                app.dependency_overrides.clear()

    def test_health_returns_503_when_db_query_fails(self) -> None:
        class _BrokenConn:
            def execute(self, *args, **kwargs):
                raise RuntimeError("db unavailable")

        app.dependency_overrides[get_db_connection] = lambda: _BrokenConn()
        try:
            client = TestClient(app)
            resp = client.get("/api/v1/health")
            self.assertEqual(resp.status_code, 503)
            self.assertIn("LadybugDB health check failed", resp.json()["detail"])
        finally:
            app.dependency_overrides.clear()


if __name__ == "__main__":
    unittest.main()
