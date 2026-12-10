import ladybug as lb


from app.graph.schema import create_graph_schema


def insert_demo_graph(conn: lb.Connection) -> None:

    # ------------------------------------
    # 1. Create document node
    # ------------------------------------

    conn.execute("""
        MERGE (d:Document {doc_id: $doc_id})
        SET d.source_key = $source_key,
            d.filename = $filename,
            d.sha256 = $sha256,
            d.document_version = $version,
            d.status = $status,
            d.created_at = $created_at
    """, parameters={
        "doc_id": "doc-001",
        "source_key": "research-paper-demo",
        "filename": "research-paper.pdf",
        "sha256": "demo-hash-001",
        "version": 1,
        "status": "processed",
        "created_at": "2026-12-10"
    })

    # ------------------------------------
    # 2. Create chunk node
    # ------------------------------------

    conn.execute("""
        MERGE (c:Chunk {chunk_id: $chunk_id})
        SET c.chunk_index = $chunk_index,
            c.page_number = $page_number,
            c.content = $content
    """, parameters={
        "chunk_id": "chunk-001",
        "chunk_index": 0,
        "page_number": 1,
        "content": "OpenAI developed GPT."
    })

    # ------------------------------------
    # 3. Create entity nodes
    # ------------------------------------

    entities = [
        {
            "id": "entity-openai",
            "name": "OpenAI",
            "normalized": "openai",
            "type": "ORGANIZATION"
        },
        {
            "id": "entity-gpt",
            "name": "GPT",
            "normalized": "gpt",
            "type": "AI_MODEL"
        }
    ]

    for entity in entities:
        conn.execute("""
            MERGE (e:Entity {entity_id: $id})
            SET e.canonical_name = $name,
                e.normalized_name = $normalized,
                e.entity_type = $type
        """, parameters=entity)

    # ------------------------------------
    # 4. Create claim node
    # ------------------------------------

    conn.execute("""
        MERGE (cl:Claim {claim_id: $claim_id})
        SET cl.predicate = $predicate,
            cl.confidence = $confidence,
            cl.evidence_text = $evidence,
            cl.extractor_version = $extractor_version,
            cl.validation_status = $status
    """, parameters={
        "claim_id": "claim-001",
        "predicate": "DEVELOPED",
        "confidence": 0.99,
        "evidence": "OpenAI developed GPT.",
        "extractor_version": "manual-v1",
        "status": "validated"
    })

    # ------------------------------------
    # 5. Connect document and chunk
    # ------------------------------------

    conn.execute("""
        MATCH (d:Document {doc_id: $doc_id}),
              (c:Chunk {chunk_id: $chunk_id})
        MERGE (d)-[:HAS_CHUNK]->(c)
    """, parameters={
        "doc_id": "doc-001",
        "chunk_id": "chunk-001"
    })

    # ------------------------------------
    # 6. Connect chunk and entities
    # ------------------------------------

    for entity_id in ["entity-openai", "entity-gpt"]:
        conn.execute("""
            MATCH (c:Chunk {chunk_id: $chunk_id}),
                  (e:Entity {entity_id: $entity_id})
            MERGE (c)-[:MENTIONS]->(e)
        """, parameters={
            "chunk_id": "chunk-001",
            "entity_id": entity_id
        })

    # ------------------------------------
    # 7. Connect entities to claim
    # ------------------------------------

    conn.execute("""
        MATCH (e:Entity {entity_id: $subject_id}),
              (cl:Claim {claim_id: $claim_id})
        MERGE (e)-[:SUBJECT_OF]->(cl)
    """, parameters={
        "subject_id": "entity-openai",
        "claim_id": "claim-001"
    })

    conn.execute("""
        MATCH (cl:Claim {claim_id: $claim_id}),
              (e:Entity {entity_id: $object_id})
        MERGE (cl)-[:OBJECT_ENTITY]->(e)
    """, parameters={
        "claim_id": "claim-001",
        "object_id": "entity-gpt"
    })

    # ------------------------------------
    # 8. Connect source chunk to claim
    # ------------------------------------

    conn.execute("""
        MATCH (c:Chunk {chunk_id: $chunk_id}),
              (cl:Claim {claim_id: $claim_id})
        MERGE (c)-[:SUPPORTS]->(cl)
    """, parameters={
        "chunk_id": "chunk-001",
        "claim_id": "claim-001"
    })


def query_demo_graph(conn: lb.Connection) -> None:

    result = conn.execute("""
        MATCH (s:Entity)-[:SUBJECT_OF]->(cl:Claim)
              -[:OBJECT_ENTITY]->(o:Entity)

        MATCH (c:Chunk)-[:SUPPORTS]->(cl)

        RETURN
            s.canonical_name AS subject,
            cl.predicate AS predicate,
            o.canonical_name AS object,
            cl.confidence AS confidence,
            cl.evidence_text AS evidence,
            c.page_number AS page
    """)

    print("\nRetrieved graph facts:")

    for row in result.rows_as_dict().get_all():
        print(row)


def main() -> None:

    # Open an on-disk database
    db = lb.Database("storage/graphflow.lbdb")

    # Create a connection
    conn = lb.Connection(db)

    # Create graph schema
    create_graph_schema(conn)

    # Insert manual nodes and relationships
    insert_demo_graph(conn)

    # Query the graph
    query_demo_graph(conn)


if __name__ == "__main__":
    main()
