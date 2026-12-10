from fastapi import APIRouter, Depends, HTTPException, Query
import ladybug as lb

from app.core.config import settings  # noqa: F401 - re-exported for test overrides
from app.db.ladybug import get_db_connection
from app.graph.repository import GraphRepository
from app.schemas.queries import (
    AlignmentQueryRequest,
    CandidateAlignmentResult,
    CandidateProfile,
    CandidateProjectSummary,
    CandidateSkillMatch,
    GraphStatsResponse,
    SkillSearchRequest,
)

router = APIRouter(prefix="/graph", tags=["graph"])


def get_graph_repository(
    conn: lb.Connection = Depends(get_db_connection),
) -> GraphRepository:
    """Build a GraphRepository backed by the request's LadybugDB connection."""
    return GraphRepository(conn)


@router.get("/stats", response_model=GraphStatsResponse)
def get_graph_stats(
    repo: GraphRepository = Depends(get_graph_repository),
) -> GraphStatsResponse:
    """Return node and valid-claim counts in the connected LadybugDB database."""
    return repo.get_graph_stats()


@router.post("/search/skills", response_model=list[CandidateSkillMatch])
def search_by_skills(
    request: SkillSearchRequest,
    repo: GraphRepository = Depends(get_graph_repository),
) -> list[CandidateSkillMatch]:
    """Retrieve candidates matching requested skills (direct or project-proven)."""
    return repo.find_candidates_by_skills(request)


@router.get("/projects", response_model=list[CandidateProjectSummary])
def list_projects(
    candidate_id: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    repo: GraphRepository = Depends(get_graph_repository),
) -> list[CandidateProjectSummary]:
    """List candidate projects, technologies used, domains, and citations."""
    return repo.get_candidate_projects(candidate_id=candidate_id, limit=limit)


@router.get("/candidates/{candidate_id}/projects", response_model=list[CandidateProjectSummary])
def get_candidate_projects(
    candidate_id: str,
    limit: int = Query(default=50, ge=1, le=200),
    repo: GraphRepository = Depends(get_graph_repository),
) -> list[CandidateProjectSummary]:
    """List projects built by a specific candidate."""
    return repo.get_candidate_projects(candidate_id=candidate_id, limit=limit)


@router.get("/candidates/{candidate_id}", response_model=CandidateProfile)
def get_candidate_profile(
    candidate_id: str,
    repo: GraphRepository = Depends(get_graph_repository),
) -> CandidateProfile:
    """Retrieve a candidate's full resume knowledge-graph profile."""
    profile = repo.get_candidate_profile(candidate_id)
    if profile is None:
        raise HTTPException(status_code=404, detail=f"Candidate '{candidate_id}' not found.")
    return profile


@router.post("/align", response_model=list[CandidateAlignmentResult])
def align_candidates(
    request: AlignmentQueryRequest,
    repo: GraphRepository = Depends(get_graph_repository),
) -> list[CandidateAlignmentResult]:
    """Score and rank candidates against required skills, preferred skills, and domains."""
    return repo.search_candidate_alignment(request)
