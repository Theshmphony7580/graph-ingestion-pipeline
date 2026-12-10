import ladybug as lb

from app.schemas.claims import NormalizedDocumentGraph
from app.schemas.documents import PDFExtractionResult


class GraphWriter:
    """Persists processed PDF documents, chunks, entities, and claims into LadybugDB."""

    def __init__(self, conn: lb.Connection) -> None:
        self.conn = conn

    def write_document_graph(
        self,
        extraction: PDFExtractionResult,
        graph: NormalizedDocumentGraph,
        document_version: int = 1,
        status: str = "processed",
    ) -> dict[str, int]:
        """Upsert Document, Chunk, Entity, Claim nodes and their graph relationships."""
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
                "source_key": graph.source_key,
                "filename": doc.filename,
                "sha256": doc.sha256,
                "version": document_version,
                "status": status,
                "created_at": doc.created_at,
            },
        )

        for chunk in extraction.chunks:
            self.conn.execute(
                """
                MERGE (ch:Chunk {chunk_id: $chunk_id})
                SET ch.chunk_index = $chunk_index,
                    ch.page_number = $page_number,
                    ch.content = $content
                """,
                parameters={
                    "chunk_id": chunk.chunk_id,
                    "chunk_index": chunk.chunk_index,
                    "page_number": chunk.page_number,
                    "content": chunk.content,
                },
            )
            self.conn.execute(
                """
                MATCH (d:Document {doc_id: $doc_id}),
                      (ch:Chunk {chunk_id: $chunk_id})
                MERGE (d)-[:HAS_CHUNK]->(ch)
                """,
                parameters={"doc_id": doc.doc_id, "chunk_id": chunk.chunk_id},
            )

        for entity in graph.entities:
            self.conn.execute(
                """
                MERGE (e:Entity {entity_id: $entity_id})
                SET e.canonical_name = $canonical_name,
                    e.normalized_name = $normalized_name,
                    e.entity_type = $entity_type
                """,
                parameters={
                    "entity_id": entity.entity_id,
                    "canonical_name": entity.canonical_name,
                    "normalized_name": entity.normalized_name,
                    "entity_type": entity.entity_type.value,
                },
            )

        for chunk_graph in graph.chunk_graphs:
            for entity in chunk_graph.entities:
                self.conn.execute(
                    """
                    MATCH (ch:Chunk {chunk_id: $chunk_id}),
                          (e:Entity {entity_id: $entity_id})
                    MERGE (ch)-[:MENTIONS]->(e)
                    """,
                    parameters={
                        "chunk_id": chunk_graph.chunk_id,
                        "entity_id": entity.entity_id,
                    },
                )

            for claim in chunk_graph.claims:
                self.conn.execute(
                    """
                    MERGE (cl:Claim {claim_id: $claim_id})
                    SET cl.predicate = $predicate,
                        cl.confidence = $confidence,
                        cl.evidence_text = $evidence_text,
                        cl.extractor_version = $extractor_version,
                        cl.validation_status = $validation_status
                    """,
                    parameters={
                        "claim_id": claim.claim_id,
                        "predicate": claim.predicate.value,
                        "confidence": claim.confidence,
                        "evidence_text": claim.evidence_text,
                        "extractor_version": claim.extractor_version,
                        "validation_status": claim.validation_status.value,
                    },
                )
                self.conn.execute(
                    """
                    MATCH (ch:Chunk {chunk_id: $chunk_id}),
                          (cl:Claim {claim_id: $claim_id})
                    MERGE (ch)-[:SUPPORTS]->(cl)
                    """,
                    parameters={
                        "chunk_id": chunk_graph.chunk_id,
                        "claim_id": claim.claim_id,
                    },
                )
                self.conn.execute(
                    """
                    MATCH (s:Entity {entity_id: $subject_id}),
                          (cl:Claim {claim_id: $claim_id}),
                          (o:Entity {entity_id: $object_id})
                    MERGE (s)-[:SUBJECT_OF]->(cl)
                    MERGE (cl)-[:OBJECT_ENTITY]->(o)
                    """,
                    parameters={
                        "subject_id": claim.subject_id,
                        "claim_id": claim.claim_id,
                        "object_id": claim.object_id,
                    },
                )

        return {
            "documents": 1,
            "chunks": len(extraction.chunks),
            "entities": len(graph.entities),
            "claims": len(graph.claims),
        }
