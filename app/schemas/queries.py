from pydantic import BaseModel, Field


class EvidenceCitation(BaseModel):
    """Provenance record tracing a graph match back to a PDF page and quote."""

    doc_id: str | None = None
    filename: str | None = None
    page_number: int | None = None
    evidence_text: str


class SkillSearchRequest(BaseModel):
    """Request payload for finding candidates who match target skills."""

    skills: list[str] = Field(min_length=1)
    include_project_skills: bool = True
    limit: int = Field(default=20, ge=1, le=100)


class CandidateSkillMatch(BaseModel):
    """Candidate match summary for a skill search query."""

    candidate_id: str
    candidate_name: str
    matched_skills: list[str] = Field(default_factory=list)
    direct_skills: list[str] = Field(default_factory=list)
    project_proven_skills: list[str] = Field(default_factory=list)
    matched_count: int = Field(ge=0)
    evidence: list[EvidenceCitation] = Field(default_factory=list)


class CandidateProjectSummary(BaseModel):
    """Summary of a project built by a candidate and its tech stack."""

    candidate_id: str
    candidate_name: str
    project_id: str
    project_name: str
    technologies: list[str] = Field(default_factory=list)
    domains: list[str] = Field(default_factory=list)
    evidence: list[EvidenceCitation] = Field(default_factory=list)


class AlignmentQueryRequest(BaseModel):
    """Structured job/role alignment query over candidate skills and domains."""

    required_skills: list[str] = Field(default_factory=list)
    preferred_skills: list[str] = Field(default_factory=list)
    target_domains: list[str] = Field(default_factory=list)
    min_match_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    limit: int = Field(default=20, ge=1, le=100)


class CandidateAlignmentResult(BaseModel):
    """Ranked candidate alignment breakdown against role requirements."""

    candidate_id: str
    candidate_name: str
    alignment_score: float = Field(ge=0.0, le=1.0)
    matched_required_skills: list[str] = Field(default_factory=list)
    missing_required_skills: list[str] = Field(default_factory=list)
    matched_preferred_skills: list[str] = Field(default_factory=list)
    project_proven_skills: list[str] = Field(default_factory=list)
    matched_domains: list[str] = Field(default_factory=list)
    projects: list[CandidateProjectSummary] = Field(default_factory=list)
    evidence: list[EvidenceCitation] = Field(default_factory=list)


class GraphStatsResponse(BaseModel):
    """Node and active-record counts for the connected LadybugDB graph."""

    documents: int = Field(ge=0)
    active_documents: int = Field(ge=0)
    chunks: int = Field(ge=0)
    entities: int = Field(ge=0)
    claims: int = Field(ge=0)
    valid_claims: int = Field(ge=0)


class CandidateProfile(BaseModel):
    """Full resume graph dossier for one candidate."""

    candidate_id: str
    candidate_name: str
    skills: list[str] = Field(default_factory=list)
    roles: list[str] = Field(default_factory=list)
    organizations: list[str] = Field(default_factory=list)
    domains: list[str] = Field(default_factory=list)
    projects: list[CandidateProjectSummary] = Field(default_factory=list)
    evidence: list[EvidenceCitation] = Field(default_factory=list)


class GraphStatsResponse(BaseModel):
    """Node and active-record counts for the connected LadybugDB graph."""

    documents: int = Field(ge=0)
    active_documents: int = Field(ge=0)
    chunks: int = Field(ge=0)
    entities: int = Field(ge=0)
    claims: int = Field(ge=0)
    valid_claims: int = Field(ge=0)
