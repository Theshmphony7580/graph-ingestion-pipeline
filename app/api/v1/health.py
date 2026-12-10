from fastapi import APIRouter, Depends, HTTPException
import ladybug as lb

from app.core.config import settings
from app.db.ladybug import get_db_connection

router = APIRouter(prefix="/health", tags=["health"])


@router.get("")
def health_check(
    conn: lb.Connection = Depends(get_db_connection),
) -> dict[str, str]:
    """Verify API availability and live LadybugDB connectivity."""
    try:
        rows = conn.execute("RETURN 1 AS ok").rows_as_dict().get_all()
        if not rows or rows[0].get("ok") != 1:
            raise RuntimeError("Unexpected LadybugDB ping response.")
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"LadybugDB health check failed: {exc}",
        ) from exc

    return {
        "status": "ok",
        "database": "connected",
        "database_path": str(settings.graph_database_path),
    }
