
import ladybug as lb


def create_graph_schema(conn: lb.Connection) -> None:
    """Create the initial GraphFlow graph schema."""

    # 1. Original documents
    conn.execute("""
        CREATE NODE TABLE IF NOT EXISTS Document (
            doc_id STRING PRIMARY KEY,
            source_key STRING,
            filename STRING,
            sha256 STRING,
            document_version INT64,
            status STRING,
            created_at STRING
        )
    """)

    # 2. Extracted document chunks
    conn.execute("""
        CREATE NODE TABLE IF NOT EXISTS Chunk (
            chunk_id STRING PRIMARY KEY,
            chunk_index INT64,
            page_number INT64,
            content STRING
        )
    """)

    # 3. Real-world entities
    conn.execute("""
        CREATE NODE TABLE IF NOT EXISTS Entity (
            entity_id STRING PRIMARY KEY,
            canonical_name STRING,
            normalized_name STRING,
            entity_type STRING
        )
    """)

    # 4. Extracted factual claims
    conn.execute("""
        CREATE NODE TABLE IF NOT EXISTS Claim (
            claim_id STRING PRIMARY KEY,
            predicate STRING,
            confidence DOUBLE,
            evidence_text STRING,
            extractor_version STRING,
            validation_status STRING
        )
    """)

    # 5. Tracks graph schema migrations
    conn.execute("""
        CREATE NODE TABLE IF NOT EXISTS SchemaMigration (
            version STRING PRIMARY KEY,
            description STRING,
            applied_at STRING
        )
    """)

    # Relationship tables

    conn.execute("""
        CREATE REL TABLE IF NOT EXISTS HAS_CHUNK(
            FROM Document TO Chunk
        )
    """)

    conn.execute("""
        CREATE REL TABLE IF NOT EXISTS MENTIONS(
            FROM Chunk TO Entity
        )
    """)

    conn.execute("""
        CREATE REL TABLE IF NOT EXISTS SUPPORTS(
            FROM Chunk TO Claim
        )
    """)

    conn.execute("""
        CREATE REL TABLE IF NOT EXISTS SUBJECT_OF(
            FROM Entity TO Claim
        )
    """)

    conn.execute("""
        CREATE REL TABLE IF NOT EXISTS OBJECT_ENTITY(
            FROM Claim TO Entity
        )
    """)

    print("Graph schema is ready!")
