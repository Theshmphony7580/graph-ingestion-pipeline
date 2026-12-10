from collections.abc import Iterator, Sequence
from contextlib import contextmanager
import time
from typing import Any

import ladybug as lb

from app.schemas.claims import (
    ClaimValidationStatus,
    GraphDeleteResult,
    GraphWriteResult,
    NormalizedChunkGraph,
    NormalizedDocumentGraph,
)
from app.schemas.documents import DocumentChunk, PDFExtractionResult
from app.schemas.entities import NormalizedEntity


class GraphWriter:
    """Persists resume document graphs atomically into LadybugDB with versioning."""

    def __init__(self, conn: lb.Connection) -> None:
        self.conn = conn

    @contextmanager
    def _transaction(self, manage_transaction: bool = True) -> Iterator[None]:
        if not manage_transaction:
            yield
            return

        self.conn.execute("BEGIN TRANSACTION")
        try:
            yield
        except Exception:
            try:
                self.conn.execute("ROLLBACK")
            except Exception:
                pass
            raise
        self.conn.execute("COMMIT")

    def _query_rows(
        self,
        cypher: str,
        parameters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        result = self.conn.execute(cypher, parameters=parameters or {})
        return result.rows_as_dict().get_all()

    def get_document(self, doc_id: str) -> dict[str, Any] | None:
        """Fetch Document metadata for doc_id if it already exists in the graph."""
        rows = self._query_rows(
            """
            MATCH (d:Document {doc_id: $doc_id})
            RETURN d.doc_id AS doc_id,
                   d.source_key AS source_key,
                   d.sha256 AS sha256,
                   d.document_version AS document_version,
                   d.status AS status
            """,
            {"doc_id": doc_id},
        )
        return rows[0] if rows else None

    def _next_version_for_source(self, source_key: str) -> int:
        rows = self._query_rows(
            """
            MATCH (d:Document {source_key: $source_key})
            RETURN MAX(d.document_version) AS max_version
            """,
            {"source_key": source_key},
        )
        max_ver = rows[0]["max_version"] if rows else None
        return (int(max_ver) if max_ver is not None else 0) + 1

    def _purge_document_contents(self, doc_id: str) -> tuple[int, int]:
        """Delete all claims and chunks belonging to doc_id while keeping Document."""
        claim_rows = self._query_rows(
            """
            MATCH (d:Document {doc_id: $doc_id})-[:HAS_CHUNK]->(ch:Chunk)-[:SUPPORTS]->(cl:Claim)
            RETURN COUNT(DISTINCT cl) AS claim_count
            """,
            {"doc_id": doc_id},
        )
        chunk_rows = self._query_rows(
            """
            MATCH (d:Document {doc_id: $doc_id})-[:HAS_CHUNK]->(ch:Chunk)
            RETURN COUNT(DISTINCT ch) AS chunk_count
            """,
            {"doc_id": doc_id},
        )
        claims_deleted = int(claim_rows[0]["claim_count"]) if claim_rows else 0
        chunks_deleted = int(chunk_rows[0]["chunk_count"]) if chunk_rows else 0

        if claims_deleted > 0:
            self.conn.execute(
                """
                MATCH (d:Document {doc_id: $doc_id})-[:HAS_CHUNK]->(ch:Chunk)-[:SUPPORTS]->(cl:Claim)
                DETACH DELETE cl
                """,
                parameters={"doc_id": doc_id},
            )
        if chunks_deleted > 0:
            self.conn.execute(
                """
                MATCH (d:Document {doc_id: $doc_id})-[:HAS_CHUNK]->(ch:Chunk)
                DETACH DELETE ch
                """,
                parameters={"doc_id": doc_id},
            )
        return claims_deleted, chunks_deleted

    def _supersede_previous_versions(
        self,
        source_key: str,
        active_doc_id: str,
    ) -> list[str]:
        """Mark older active Documents and their valid Claims under source_key as superseded."""
        prior_rows = self._query_rows(
            """
            MATCH (d:Document {source_key: $source_key})
            WHERE d.doc_id <> $active_doc_id AND d.status <> 'superseded'
            RETURN d.doc_id AS doc_id
            """,
            {"source_key": source_key, "active_doc_id": active_doc_id},
        )
        superseded_ids = [row["doc_id"] for row in prior_rows]
        if not superseded_ids:
            return []

        self.conn.execute(
            """
            MATCH (d:Document {source_key: $source_key})-[:HAS_CHUNK]->(:Chunk)-[:SUPPORTS]->(cl:Claim)
            WHERE d.doc_id <> $active_doc_id
              AND cl.validation_status = $valid_status
            SET cl.validation_status = $superseded_status
            """,
            parameters={
                "source_key": source_key,
                "active_doc_id": active_doc_id,
                "valid_status": ClaimValidationStatus.VALID.value,
                "superseded_status": ClaimValidationStatus.SUPERSEDED.value,
            },
        )
        self.conn.execute(
            """
            MATCH (d:Document {source_key: $source_key})
            WHERE d.doc_id <> $active_doc_id AND d.status <> 'superseded'
            SET d.status = 'superseded'
            """,
            parameters={
                "source_key": source_key,
                "active_doc_id": active_doc_id,
            },
        )
        return superseded_ids

    def _upsert_document_node(
        self,
        extraction: PDFExtractionResult,
        source_key: str,
        document_version: int,
        status: str,
    ) -> None:
        doc = extraction.file
        self.conn.execute(
            """
            MERGE (d:Document {doc_id: $doc_id})
            SET d.source_key = $source_key,
                d.filename = $filename,
                d.sha256 = $sha256,
                d.document_version = $version,
                d.status = $status,
                d.created_at = $created_at
            """,
            parameters={
                "doc_id": doc.doc_id,
                "source_key": source_key,
                "filename": doc.filename,
                "sha256": doc.sha256,
                "version": document_version,
                "status": status,
                "created_at": doc.created_at,
            },
        )

    def _batch_upsert_chunks(
        self,
        doc_id: str,
        chunks: Sequence[DocumentChunk],
    ) -> int:
        if not chunks:
            return 0

        rows = [
            {
                "doc_id": doc_id,
                "chunk_id": chunk.chunk_id,
                "chunk_index": chunk.chunk_index,
                "page_number": chunk.page_number,
                "content": chunk.content,
            }
            for chunk in chunks
        ]
        self.conn.execute(
            """
            UNWIND $rows AS row
            MERGE (ch:Chunk {chunk_id: row.chunk_id})
            SET ch.chunk_index = row.chunk_index,
                ch.page_number = row.page_number,
                ch.content = row.content
            WITH ch, row
            MATCH (d:Document {doc_id: row.doc_id})
            MERGE (d)-[:HAS_CHUNK]->(ch)
            """,
            parameters={"rows": rows},
        )
        return len(rows)

    def _batch_upsert_entities(self, entities: Sequence[NormalizedEntity]) -> int:
        if not entities:
            return 0

        rows = [
            {
                "entity_id": entity.entity_id,
                "canonical_name": entity.canonical_name,
                "normalized_name": entity.normalized_name,
                "entity_type": entity.entity_type.value,
            }
            for entity in entities
        ]
        self.conn.execute(
            """
            UNWIND $rows AS row
            MERGE (e:Entity {entity_id: row.entity_id})
            SET e.canonical_name = row.canonical_name,
                e.normalized_name = row.normalized_name,
                e.entity_type = row.entity_type
            """,
            parameters={"rows": rows},
        )
        return len(rows)

    def _batch_link_mentions(
        self,
        chunk_graphs: Sequence[NormalizedChunkGraph],
    ) -> int:
        seen: set[tuple[str, str]] = set()
        rows: list[dict[str, str]] = []
        for chunk_graph in chunk_graphs:
            for entity in chunk_graph.entities:
                pair = (chunk_graph.chunk_id, entity.entity_id)
                if pair not in seen:
                    seen.add(pair)
                    rows.append({
                        "chunk_id": chunk_graph.chunk_id,
                        "entity_id": entity.entity_id,
                    })

        if not rows:
            return 0

        self.conn.execute(
            """
            UNWIND $rows AS row
            MATCH (ch:Chunk {chunk_id: row.chunk_id}),
                  (e:Entity {entity_id: row.entity_id})
            MERGE (ch)-[:MENTIONS]->(e)
            """,
            parameters={"rows": rows},
        )
        return len(rows)

    def _batch_upsert_claims(
        self,
        chunk_graphs: Sequence[NormalizedChunkGraph],
    ) -> int:
        seen_claims: set[str] = set()
        rows: list[dict[str, Any]] = []
        for chunk_graph in chunk_graphs:
            for claim in chunk_graph.claims:
                if claim.claim_id in seen_claims:
                    continue
                seen_claims.add(claim.claim_id)
                rows.append({
                    "claim_id": claim.claim_id,
                    "chunk_id": chunk_graph.chunk_id,
                    "subject_id": claim.subject_id,
                    "object_id": claim.object_id,
                    "predicate": claim.predicate.value,
                    "confidence": claim.confidence,
                    "evidence_text": claim.evidence_text,
                    "extractor_version": claim.extractor_version,
                    "validation_status": claim.validation_status.value,
                })

        if not rows:
            return 0

        self.conn.execute(
            """
            UNWIND $rows AS row
            MERGE (cl:Claim {claim_id: row.claim_id})
            SET cl.predicate = row.predicate,
                cl.confidence = row.confidence,
                cl.evidence_text = row.evidence_text,
                cl.extractor_version = row.extractor_version,
                cl.validation_status = row.validation_status
            """,
            parameters={"rows": rows},
        )
        self.conn.execute(
            """
            UNWIND $rows AS row
            MATCH (ch:Chunk {chunk_id: row.chunk_id}),
                  (cl:Claim {claim_id: row.claim_id}),
                  (s:Entity {entity_id: row.subject_id}),
                  (o:Entity {entity_id: row.object_id})
            MERGE (ch)-[:SUPPORTS]->(cl)
            MERGE (s)-[:SUBJECT_OF]->(cl)
            MERGE (cl)-[:OBJECT_ENTITY]->(o)
            """,
            parameters={"rows": rows},
        )
        return len(rows)

    def write_document_graph(
        self,
        extraction: PDFExtractionResult,
        graph: NormalizedDocumentGraph,
        document_version: int | None = None,
        status: str = "processed",
        replace_existing: bool = False,
        supersede_previous: bool = True,
        manage_transaction: bool = True,
    ) -> GraphWriteResult:
        """Atomically persist Document, Chunks, Entities, Claims, and relationships."""
        started = time.perf_counter()
        doc = extraction.file

        with self._transaction(manage_transaction=manage_transaction):
            existing = self.get_document(doc.doc_id)
            if (
                existing is not None
                and existing["status"] == "processed"
                and not replace_existing
            ):
                elapsed_ms = round((time.perf_counter() - started) * 1000, 3)
                return GraphWriteResult(
                    doc_id=doc.doc_id,
                    source_key=existing["source_key"] or graph.source_key,
                    document_version=int(existing["document_version"]),
                    status=existing["status"],
                    skipped_duplicate=True,
                    superseded_doc_ids=[],
                    chunks_written=0,
                    entities_written=0,
                    claims_written=0,
                    relationships_written=0,
                    duration_ms=elapsed_ms,
                )

            if existing is not None and replace_existing:
                self._purge_document_contents(doc.doc_id)
                resolved_version = (
                    document_version
                    if document_version is not None
                    else int(existing["document_version"])
                )
            else:
                resolved_version = (
                    document_version
                    if document_version is not None
                    else self._next_version_for_source(graph.source_key)
                )

            superseded_ids = (
                self._supersede_previous_versions(graph.source_key, doc.doc_id)
                if supersede_previous
                else []
            )

            self._upsert_document_node(
                extraction=extraction,
                source_key=graph.source_key,
                document_version=resolved_version,
                status=status,
            )
            chunks_written = self._batch_upsert_chunks(doc.doc_id, extraction.chunks)
            entities_written = self._batch_upsert_entities(graph.entities)
            mentions_written = self._batch_link_mentions(graph.chunk_graphs)
            claims_written = self._batch_upsert_claims(graph.chunk_graphs)

        relationships_written = chunks_written + mentions_written + (claims_written * 3)
        elapsed_ms = round((time.perf_counter() - started) * 1000, 3)
        return GraphWriteResult(
            doc_id=doc.doc_id,
            source_key=graph.source_key,
            document_version=resolved_version,
            status=status,
            skipped_duplicate=False,
            superseded_doc_ids=superseded_ids,
            chunks_written=chunks_written,
            entities_written=entities_written,
            claims_written=claims_written,
            relationships_written=relationships_written,
            duration_ms=elapsed_ms,
        )

    def delete_document_graph(
        self,
        doc_id: str,
        cleanup_orphan_entities: bool = True,
        manage_transaction: bool = True,
    ) -> GraphDeleteResult:
        """Atomically delete a Document's chunks/claims and optionally prune orphan entities."""
        with self._transaction(manage_transaction=manage_transaction):
            existing = self.get_document(doc_id)
            if existing is None:
                return GraphDeleteResult(doc_id=doc_id, deleted=False)

            claims_deleted, chunks_deleted = self._purge_document_contents(doc_id)
            self.conn.execute(
                "MATCH (d:Document {doc_id: $doc_id}) DETACH DELETE d",
                parameters={"doc_id": doc_id},
            )

            orphan_count = 0
            if cleanup_orphan_entities:
                orphan_rows = self._query_rows(
                    """
                    MATCH (e:Entity)
                    WHERE NOT EXISTS { MATCH (e)-[]-() }
                    RETURN COUNT(e) AS orphan_count
                    """
                )
                orphan_count = int(orphan_rows[0]["orphan_count"]) if orphan_rows else 0
                if orphan_count > 0:
                    self.conn.execute(
                        """
                        MATCH (e:Entity)
                        WHERE NOT EXISTS { MATCH (e)-[]-() }
                        DETACH DELETE e
                        """
                    )

        return GraphDeleteResult(
            doc_id=doc_id,
            deleted=True,
            claims_deleted=claims_deleted,
            chunks_deleted=chunks_deleted,
            orphan_entities_deleted=orphan_count,
        )
