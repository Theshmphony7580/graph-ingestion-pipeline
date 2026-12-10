from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.v1.router import api_router
from app.core.config import settings
from app.core.logging import configure_logging
from app.db.ladybug import LadybugDatabase

configure_logging()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Open LadybugDB and ensure schema on startup; release DB handle on shutdown."""
    db = LadybugDatabase(settings.graph_database_path)
    with db.connection(ensure_schema=True):
        pass
    app.state.db = db
    try:
        yield
    finally:
        db.close()
        if getattr(app.state, "db", None) is db:
            app.state.db = None


app = FastAPI(title="GraphFlow", lifespan=lifespan)
app.include_router(api_router, prefix="/api/v1")
