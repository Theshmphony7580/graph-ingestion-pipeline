from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
import threading

from fastapi import Depends, Request
import ladybug as lb

from app.core.config import settings
from app.graph.schema import create_graph_schema

_LOCK = threading.Lock()
_DISK_DATABASES: dict[str, lb.Database] = {}
_INITIALIZED_SCHEMAS: set[str] = set()


class LadybugDatabase:
    """Manages LadybugDB database lifecycle, schema initialization, and connections."""

    def __init__(self, database_path: str | Path | None = None) -> None:
        self.database_path = str(database_path or settings.graph_database_path)
        self._memory_db: lb.Database | None = None
        self._memory_schema_initialized = False

    def _resolved_key(self) -> str:
        if self.database_path == ":memory:":
            return ":memory:"
        return str(Path(self.database_path).resolve())

    def open(self) -> lb.Database:
        """Open (or return cached) LadybugDB Database for this path."""
        if self.database_path == ":memory:":
            if self._memory_db is None:
                self._memory_db = lb.Database(":memory:")
            return self._memory_db

        key = self._resolved_key()
        with _LOCK:
            db = _DISK_DATABASES.get(key)
            if db is None:
                Path(key).parent.mkdir(parents=True, exist_ok=True)
                db = lb.Database(key)
                _DISK_DATABASES[key] = db
            return db

    def connect(self, ensure_schema: bool = False) -> lb.Connection:
        """Create a LadybugDB connection and optionally ensure the graph schema exists."""
        conn = lb.Connection(self.open())
        if ensure_schema:
            if self.database_path == ":memory:":
                if not self._memory_schema_initialized:
                    create_graph_schema(conn)
                    self._memory_schema_initialized = True
            else:
                key = self._resolved_key()
                with _LOCK:
                    if key not in _INITIALIZED_SCHEMAS:
                        create_graph_schema(conn)
                        _INITIALIZED_SCHEMAS.add(key)
        return conn

    @contextmanager
    def connection(self, ensure_schema: bool = False) -> Iterator[lb.Connection]:
        """Yield a LadybugDB connection and close it on exit."""
        conn = self.connect(ensure_schema=ensure_schema)
        try:
            yield conn
        finally:
            conn.close()

    def close(self) -> None:
        """Close the underlying Database handle and release file locks."""
        if self.database_path == ":memory:":
            if self._memory_db is not None:
                self._memory_db.close()
                self._memory_db = None
            self._memory_schema_initialized = False
            return

        key = self._resolved_key()
        with _LOCK:
            _INITIALIZED_SCHEMAS.discard(key)
            db = _DISK_DATABASES.pop(key, None)
            if db is not None:
                db.close()

    def ping(self) -> bool:
        """Verify LadybugDB responsiveness by running a lightweight query."""
        with self.connection(ensure_schema=True) as conn:
            rows = conn.execute("RETURN 1 AS ok").rows_as_dict().get_all()
        return bool(rows and rows[0].get("ok") == 1)


def get_ladybug_db(request: Request) -> LadybugDatabase:
    """Resolve the active LadybugDatabase from FastAPI app state or current settings."""
    configured_path = str(settings.graph_database_path)
    state_db = getattr(request.app.state, "db", None)
    if isinstance(state_db, LadybugDatabase) and state_db.database_path == configured_path:
        return state_db
    return LadybugDatabase(configured_path)


def get_db_connection(
    db: LadybugDatabase = Depends(get_ladybug_db),
) -> Iterator[lb.Connection]:
    """FastAPI dependency yielding a schema-ready LadybugDB connection."""
    with db.connection(ensure_schema=True) as conn:
        yield conn
