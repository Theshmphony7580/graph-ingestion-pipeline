from collections import defaultdict
from typing import Any

import ladybug as lb

from app.ingestion.normalizer import Normalizer
from app.schemas.documents import StoredDocumentRecord
from app.schemas.entities import EntityType
from app.schemas.queries import (
    AlignmentQueryRequest,
    CandidateAlignmentResult,
    CandidateProfile,
    CandidateProjectSummary,
    CandidateSkillMatch,
    EvidenceCitation,
    GraphStatsResponse,
    SkillSearchRequest,
)


def _append_citation(
    citations: list[EvidenceCitation],
    seen: set[tuple[str | None, int | None, str]],
    row: dict[str, Any],
) -> None:
    evidence_text = row.get("evidence_text")
    if not evidence_text:
        return
    doc_id = row.get("doc_id")
    page_number = row.get("page_number")
    key = (doc_id, page_number, evidence_text)
    if key in seen:
        return
    seen.add(key)
    citations.append(
        EvidenceCitation(
            doc_id=doc_id,
            filename=row.get("filename"),
            page_number=int(page_number) if page_number is not None else None,
            evidence_text=evidence_text,
        )
    )


class GraphRepository:
    """Executes resume retrieval queries over the LadybugDB knowledge graph."""

    def __init__(
        self,
        conn: lb.Connection,
        normalizer: Normalizer | None = None,
    ) -> None:
        self.conn = conn
        self.normalizer = normalizer or Normalizer()

    def _query_rows(
        self,
        cypher: str,
        parameters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        result = self.conn.execute(cypher, parameters=parameters or {})
        return result.rows_as_dict().get_all()

    def _fetch_skill_rows(
        self,
        skills: list[str] | None = None,
        include_project_skills: bool = True,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Fetch direct HAS_SKILL rows and optional project BUILT->USES_TECH rows."""
        skill_filter = "AND s.normalized_name IN $skills" if skills is not None else ""
        params = {"skills": skills} if skills is not None else {}

        direct_rows = self._query_rows(
            f"""
            MATCH (p:Entity)-[:SUBJECT_OF]->(cl:Claim)-[:OBJECT_ENTITY]->(s:Entity)
            WHERE p.entity_type = 'PERSON'
              AND cl.predicate = 'HAS_SKILL'
              AND cl.validation_status = 'valid'
              AND s.entity_type = 'SKILL'
              {skill_filter}
            OPTIONAL MATCH (d:Document)-[:HAS_CHUNK]->(ch:Chunk)-[:SUPPORTS]->(cl)
            RETURN p.entity_id AS candidate_id,
                   p.canonical_name AS candidate_name,
                   s.normalized_name AS skill_norm,
                   s.canonical_name AS skill_name,
                   cl.evidence_text AS evidence_text,
                   ch.page_number AS page_number,
                   d.doc_id AS doc_id,
                   d.filename AS filename
            """,
            params,
        )

        proven_rows: list[dict[str, Any]] = []
        if include_project_skills:
            proven_rows = self._query_rows(
                f"""
                MATCH (p:Entity)-[:SUBJECT_OF]->(c1:Claim)-[:OBJECT_ENTITY]->(proj:Entity),
                      (proj)-[:SUBJECT_OF]->(c2:Claim)-[:OBJECT_ENTITY]->(s:Entity)
                WHERE p.entity_type = 'PERSON'
                  AND c1.predicate = 'BUILT'
                  AND c1.validation_status = 'valid'
                  AND proj.entity_type = 'PROJECT'
                  AND c2.predicate = 'USES_TECH'
                  AND c2.validation_status = 'valid'
                  AND s.entity_type = 'SKILL'
                  {skill_filter}
                OPTIONAL MATCH (d:Document)-[:HAS_CHUNK]->(ch:Chunk)-[:SUPPORTS]->(c2)
                RETURN p.entity_id AS candidate_id,
                       p.canonical_name AS candidate_name,
                       s.normalized_name AS skill_norm,
                       s.canonical_name AS skill_name,
                       c2.evidence_text AS evidence_text,
                       ch.page_number AS page_number,
                       d.doc_id AS doc_id,
                       d.filename AS filename
                """,
                params,
            )

        return direct_rows, proven_rows

    def find_candidates_by_skills(
        self,
        request: SkillSearchRequest,
    ) -> list[CandidateSkillMatch]:
        """Retrieve candidates matching requested skills via direct and/or project claims."""
        target_norms = self.normalizer.normalize_skill_terms(request.skills)
        if not target_norms:
            return []

        buckets: dict[str, dict[str, Any]] = {}

        def _ensure_bucket(candidate_id: str, candidate_name: str) -> dict[str, Any]:
            if candidate_id not in buckets:
                buckets[candidate_id] = {
                    "candidate_id": candidate_id,
                    "candidate_name": candidate_name,
                    "direct": {},
                    "proven": {},
                    "evidence": [],
                    "seen_citations": set(),
                }
            return buckets[candidate_id]

        direct_rows, proven_rows = self._fetch_skill_rows(
            skills=target_norms,
            include_project_skills=request.include_project_skills,
        )
        for row in direct_rows:
            bucket = _ensure_bucket(row["candidate_id"], row["candidate_name"])
            bucket["direct"][row["skill_norm"]] = row["skill_name"]
            _append_citation(bucket["evidence"], bucket["seen_citations"], row)

        for row in proven_rows:
            bucket = _ensure_bucket(row["candidate_id"], row["candidate_name"])
            bucket["proven"][row["skill_norm"]] = row["skill_name"]
            _append_citation(bucket["evidence"], bucket["seen_citations"], row)

        results: list[CandidateSkillMatch] = []
        for bucket in buckets.values():
            combined = {**bucket["direct"], **bucket["proven"]}
            direct_skills = sorted(bucket["direct"].values())
            proven_skills = sorted(bucket["proven"].values())
            matched_skills = sorted(combined.values())
            results.append(
                CandidateSkillMatch(
                    candidate_id=bucket["candidate_id"],
                    candidate_name=bucket["candidate_name"],
                    matched_skills=matched_skills,
                    direct_skills=direct_skills,
                    project_proven_skills=proven_skills,
                    matched_count=len(matched_skills),
                    evidence=bucket["evidence"],
                )
            )

        results.sort(
            key=lambda item: (
                -item.matched_count,
                -len(item.project_proven_skills),
                item.candidate_name.lower(),
            )
        )
        return results[: request.limit]

    def get_candidate_projects(
        self,
        candidate_id: str | None = None,
        limit: int = 50,
    ) -> list[CandidateProjectSummary]:
        """Retrieve candidate projects along with technologies, domains, and citations."""
        rows = self._query_rows(
            """
            MATCH (p:Entity)-[:SUBJECT_OF]->(c1:Claim)-[:OBJECT_ENTITY]->(proj:Entity)
            WHERE p.entity_type = 'PERSON'
              AND c1.predicate = 'BUILT'
              AND c1.validation_status = 'valid'
              AND proj.entity_type = 'PROJECT'
              AND ($candidate_id = '' OR p.entity_id = $candidate_id)
            OPTIONAL MATCH (proj)-[:SUBJECT_OF]->(c2:Claim)-[:OBJECT_ENTITY]->(tech:Entity)
            WHERE c2.predicate = 'USES_TECH'
              AND c2.validation_status = 'valid'
              AND tech.entity_type = 'SKILL'
            OPTIONAL MATCH (proj)-[:SUBJECT_OF]->(c3:Claim)-[:OBJECT_ENTITY]->(dom:Entity)
            WHERE c3.predicate = 'SPECIALIZES_IN'
              AND c3.validation_status = 'valid'
              AND dom.entity_type = 'DOMAIN'
            OPTIONAL MATCH (d:Document)-[:HAS_CHUNK]->(ch:Chunk)-[:SUPPORTS]->(c1)
            RETURN p.entity_id AS candidate_id,
                   p.canonical_name AS candidate_name,
                   proj.entity_id AS project_id,
                   proj.canonical_name AS project_name,
                   tech.canonical_name AS tech_name,
                   dom.canonical_name AS domain_name,
                   c1.evidence_text AS evidence_text,
                   ch.page_number AS page_number,
                   d.doc_id AS doc_id,
                   d.filename AS filename
            """,
            {"candidate_id": candidate_id or ""},
        )

        grouped: dict[tuple[str, str], dict[str, Any]] = {}
        for row in rows:
            key = (row["candidate_id"], row["project_id"])
            if key not in grouped:
                grouped[key] = {
                    "candidate_id": row["candidate_id"],
                    "candidate_name": row["candidate_name"],
                    "project_id": row["project_id"],
                    "project_name": row["project_name"],
                    "technologies": set(),
                    "domains": set(),
                    "evidence": [],
                    "seen_citations": set(),
                }
            entry = grouped[key]
            if row.get("tech_name"):
                entry["technologies"].add(row["tech_name"])
            if row.get("domain_name"):
                entry["domains"].add(row["domain_name"])
            _append_citation(entry["evidence"], entry["seen_citations"], row)

        projects = [
            CandidateProjectSummary(
                candidate_id=item["candidate_id"],
                candidate_name=item["candidate_name"],
                project_id=item["project_id"],
                project_name=item["project_name"],
                technologies=sorted(item["technologies"]),
                domains=sorted(item["domains"]),
                evidence=item["evidence"],
            )
            for item in grouped.values()
        ]
        projects.sort(key=lambda p: (p.candidate_name.lower(), p.project_name.lower()))
        return projects[:limit]

    def search_candidate_alignment(
        self,
        request: AlignmentQueryRequest,
    ) -> list[CandidateAlignmentResult]:
        """Score and rank candidates against required skills, preferred skills, and domains."""
        req_norms = self.normalizer.normalize_skill_terms(request.required_skills)
        pref_norms = self.normalizer.normalize_skill_terms(request.preferred_skills)
        domain_norms = self.normalizer.normalize_domain_terms(request.target_domains)
        if not req_norms and not pref_norms and not domain_norms:
            return []

        req_display = {
            norm: self.normalizer.normalize_name(raw, EntityType.SKILL)[0]
            for raw, norm in (
                (r, self.normalizer.normalize_name(r, EntityType.SKILL)[1])
                for r in request.required_skills
                if r.strip()
            )
        }

        candidates = self._query_rows(
            """
            MATCH (p:Entity)
            WHERE p.entity_type = 'PERSON'
            RETURN p.entity_id AS candidate_id, p.canonical_name AS candidate_name
            """
        )
        if not candidates:
            return []

        all_projects = self.get_candidate_projects(limit=500)
        projects_by_candidate: dict[str, list[CandidateProjectSummary]] = defaultdict(list)
        for proj in all_projects:
            projects_by_candidate[proj.candidate_id].append(proj)

        direct_skill_rows, proven_skill_rows = self._fetch_skill_rows(
            skills=None,
            include_project_skills=True,
        )
        direct_skills_map: dict[str, dict[str, str]] = defaultdict(dict)
        skill_citations: dict[str, list[EvidenceCitation]] = defaultdict(list)
        skill_citation_keys: dict[str, set[tuple[str | None, int | None, str]]] = defaultdict(set)
        for row in direct_skill_rows:
            cid = row["candidate_id"]
            direct_skills_map[cid][row["skill_norm"]] = row["skill_name"]
            _append_citation(skill_citations[cid], skill_citation_keys[cid], row)

        proven_skills_map: dict[str, dict[str, str]] = defaultdict(dict)
        for row in proven_skill_rows:
            cid = row["candidate_id"]
            proven_skills_map[cid][row["skill_norm"]] = row["skill_name"]
            _append_citation(skill_citations[cid], skill_citation_keys[cid], row)

        domain_rows = self._query_rows(
            """
            MATCH (p:Entity)-[:SUBJECT_OF]->(cl:Claim)-[:OBJECT_ENTITY]->(dom:Entity)
            WHERE p.entity_type = 'PERSON'
              AND cl.predicate = 'SPECIALIZES_IN'
              AND cl.validation_status = 'valid'
              AND dom.entity_type = 'DOMAIN'
            RETURN p.entity_id AS candidate_id,
                   dom.normalized_name AS domain_norm,
                   dom.canonical_name AS domain_name
            """
        )
        domains_map: dict[str, dict[str, str]] = defaultdict(dict)
        for row in domain_rows:
            domains_map[row["candidate_id"]][row["domain_norm"]] = row["domain_name"]

        for cid, projs in projects_by_candidate.items():
            for proj in projs:
                for dom_name in proj.domains:
                    _, dom_norm = self.normalizer.normalize_name(dom_name, EntityType.DOMAIN)
                    domains_map[cid][dom_norm] = dom_name

        results: list[CandidateAlignmentResult] = []
        for cand in candidates:
            cid = cand["candidate_id"]
            cname = cand["candidate_name"]
            all_skills = {**direct_skills_map[cid], **proven_skills_map[cid]}
            cand_proven = proven_skills_map[cid]
            cand_domains = domains_map[cid]

            matched_req = [all_skills[n] for n in req_norms if n in all_skills]
            missing_req = [req_display[n] for n in req_norms if n not in all_skills]
            proven_req = [cand_proven[n] for n in req_norms if n in cand_proven]
            matched_pref = [all_skills[n] for n in pref_norms if n in all_skills]
            matched_domains = [cand_domains[n] for n in domain_norms if n in cand_domains]

            active_weight = 0.0
            weighted_sum = 0.0
            if req_norms:
                active_weight += 0.65
                req_cov = len(matched_req) / len(req_norms)
                proven_cov = len(proven_req) / len(req_norms)
                req_score = min(1.0, req_cov * 0.85 + proven_cov * 0.15)
                weighted_sum += 0.65 * req_score
            if pref_norms:
                active_weight += 0.20
                weighted_sum += 0.20 * (len(matched_pref) / len(pref_norms))
            if domain_norms:
                active_weight += 0.15
                weighted_sum += 0.15 * (len(matched_domains) / len(domain_norms))

            alignment_score = round(weighted_sum / active_weight, 4) if active_weight > 0 else 0.0
            req_ratio = (len(matched_req) / len(req_norms)) if req_norms else alignment_score

            if alignment_score == 0.0 or req_ratio < request.min_match_ratio:
                continue

            req_and_pref_set = set(req_norms) | set(pref_norms)
            proven_matching_skills = sorted({
                cand_proven[n] for n in cand_proven if n in req_and_pref_set
            })

            combined_evidence = list(skill_citations[cid])
            seen_ev = set(skill_citation_keys[cid])
            for proj in projects_by_candidate[cid]:
                for cit in proj.evidence:
                    key = (cit.doc_id, cit.page_number, cit.evidence_text)
                    if key not in seen_ev:
                        seen_ev.add(key)
                        combined_evidence.append(cit)

            results.append(
                CandidateAlignmentResult(
                    candidate_id=cid,
                    candidate_name=cname,
                    alignment_score=alignment_score,
                    matched_required_skills=matched_req,
                    missing_required_skills=missing_req,
                    matched_preferred_skills=matched_pref,
                    project_proven_skills=proven_matching_skills,
                    matched_domains=matched_domains,
                    projects=projects_by_candidate[cid],
                    evidence=combined_evidence,
                )
            )

        results.sort(
            key=lambda item: (
                -item.alignment_score,
                -len(item.matched_required_skills),
                -len(item.project_proven_skills),
                item.candidate_name.lower(),
            )
        )
        return results[: request.limit]

    def get_candidate_profile(self, candidate_id: str) -> CandidateProfile | None:
        """Retrieve a candidate's full extracted skills, roles, organizations, domains, and projects."""
        cand_rows = self._query_rows(
            """
            MATCH (p:Entity {entity_id: $candidate_id})
            WHERE p.entity_type = 'PERSON'
            RETURN p.entity_id AS candidate_id, p.canonical_name AS candidate_name
            """,
            {"candidate_id": candidate_id},
        )
        if not cand_rows:
            return None

        candidate_name = cand_rows[0]["candidate_name"]
        rows = self._query_rows(
            """
            MATCH (p:Entity {entity_id: $candidate_id})-[:SUBJECT_OF]->(cl:Claim)-[:OBJECT_ENTITY]->(obj:Entity)
            WHERE cl.validation_status = 'valid'
            OPTIONAL MATCH (d:Document)-[:HAS_CHUNK]->(ch:Chunk)-[:SUPPORTS]->(cl)
            RETURN cl.predicate AS predicate,
                   obj.entity_type AS object_type,
                   obj.canonical_name AS object_name,
                   cl.evidence_text AS evidence_text,
                   ch.page_number AS page_number,
                   d.doc_id AS doc_id,
                   d.filename AS filename
            """,
            {"candidate_id": candidate_id},
        )

        skills: set[str] = set()
        roles: set[str] = set()
        organizations: set[str] = set()
        domains: set[str] = set()
        evidence: list[EvidenceCitation] = []
        seen_ev: set[tuple[str | None, int | None, str]] = set()

        for row in rows:
            _append_citation(evidence, seen_ev, row)
            pred = row["predicate"]
            name = row["object_name"]
            if pred == "HAS_SKILL":
                skills.add(name)
            elif pred == "HELD_ROLE":
                roles.add(name)
            elif pred == "WORKED_AT":
                organizations.add(name)
            elif pred == "SPECIALIZES_IN":
                domains.add(name)

        projects = self.get_candidate_projects(candidate_id=candidate_id)
        for proj in projects:
            skills.update(proj.technologies)
            domains.update(proj.domains)
            for cit in proj.evidence:
                key = (cit.doc_id, cit.page_number, cit.evidence_text)
                if key not in seen_ev:
                    seen_ev.add(key)
                    evidence.append(cit)

        return CandidateProfile(
            candidate_id=candidate_id,
            candidate_name=candidate_name,
            skills=sorted(skills),
            roles=sorted(roles),
            organizations=sorted(organizations),
            domains=sorted(domains),
            projects=projects,
            evidence=evidence,
        )

    def list_documents(
        self,
        status: str | None = None,
        limit: int = 100,
    ) -> list[StoredDocumentRecord]:
        """List persisted Document records stored in LadybugDB."""
        where_clause = "WHERE d.status = $status" if status else ""
        params: dict[str, Any] = {"limit": limit}
        if status:
            params["status"] = status

        rows = self._query_rows(
            f"""
            MATCH (d:Document)
            {where_clause}
            RETURN d.doc_id AS doc_id,
                   d.source_key AS source_key,
                   d.filename AS filename,
                   d.sha256 AS sha256,
                   d.document_version AS document_version,
                   d.status AS status,
                   d.created_at AS created_at
            ORDER BY d.created_at DESC, d.document_version DESC
            LIMIT $limit
            """,
            params,
        )
        return [StoredDocumentRecord(**row) for row in rows]

    def get_graph_stats(self) -> GraphStatsResponse:
        """Return node and active-claim counts across the LadybugDB graph."""
        queries = {
            "documents": "MATCH (n:Document) RETURN COUNT(n) AS c",
            "active_documents": "MATCH (n:Document) WHERE n.status = 'processed' RETURN COUNT(n) AS c",
            "chunks": "MATCH (n:Chunk) RETURN COUNT(n) AS c",
            "entities": "MATCH (n:Entity) RETURN COUNT(n) AS c",
            "claims": "MATCH (n:Claim) RETURN COUNT(n) AS c",
            "valid_claims": "MATCH (n:Claim) WHERE n.validation_status = 'valid' RETURN COUNT(n) AS c",
        }
        counts = {
            field: int(self._query_rows(cypher)[0]["c"])
            for field, cypher in queries.items()
        }
        return GraphStatsResponse(**counts)
