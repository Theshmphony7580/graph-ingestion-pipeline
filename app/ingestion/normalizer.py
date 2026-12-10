from collections.abc import Sequence
import hashlib
import re

from app.core.config import settings
from app.schemas.claims import (
    ClaimValidationStatus,
    NormalizedChunkGraph,
    NormalizedClaim,
    NormalizedDocumentGraph,
    RejectedClaim,
    ValidationResult,
)
from app.schemas.entities import EntityType, ExtractedEntity, NormalizedEntity

_WHITESPACE_RE = re.compile(r"\s+")
_COMPACT_RE = re.compile(r"[\s._-]+")
_PERSON_PREFIX_RE = re.compile(r"^(?:mr|mrs|ms|dr|prof)\.?\s+", re.IGNORECASE)

_SCOPED_ENTITY_TYPES = frozenset({EntityType.PERSON, EntityType.PROJECT})

# Keys are compact-normalized (spaces, dots, hyphens, underscores removed, lowercased).
DEFAULT_SKILL_ALIASES: dict[str, tuple[str, str]] = {
    "python": ("Python", "python"),
    "python3": ("Python", "python"),
    "py": ("Python", "python"),
    "javascript": ("JavaScript", "javascript"),
    "js": ("JavaScript", "javascript"),
    "typescript": ("TypeScript", "typescript"),
    "ts": ("TypeScript", "typescript"),
    "c++": ("C++", "cpp"),
    "cpp": ("C++", "cpp"),
    "cplusplus": ("C++", "cpp"),
    "c#": ("C#", "csharp"),
    "csharp": ("C#", "csharp"),
    "net": ("NET", "dotnet"),
    "dotnet": (".NET", "dotnet"),
    "dotnetcore": (".NET", "dotnet"),
    "aspnet": ("ASP.NET", "aspnet"),
    "aspnetcore": ("ASP.NET", "aspnet"),
    "react": ("React", "react"),
    "reactjs": ("React", "react"),
    "nextjs": ("Next.js", "nextjs"),
    "next": ("Next.js", "nextjs"),
    "vue": ("Vue.js", "vuejs"),
    "vuejs": ("Vue.js", "vuejs"),
    "node": ("Node.js", "nodejs"),
    "nodejs": ("Node.js", "nodejs"),
    "fastapi": ("FastAPI", "fastapi"),
    "django": ("Django", "django"),
    "flask": ("Flask", "flask"),
    "langchain": ("LangChain", "langchain"),
    "langgraph": ("LangGraph", "langgraph"),
    "postgres": ("PostgreSQL", "postgresql"),
    "postgresql": ("PostgreSQL", "postgresql"),
    "psql": ("PostgreSQL", "postgresql"),
    "mysql": ("MySQL", "mysql"),
    "mongo": ("MongoDB", "mongodb"),
    "mongodb": ("MongoDB", "mongodb"),
    "redis": ("Redis", "redis"),
    "sqlite": ("SQLite", "sqlite"),
    "ladybug": ("LadybugDB", "ladybugdb"),
    "ladybugdb": ("LadybugDB", "ladybugdb"),
    "docker": ("Docker", "docker"),
    "k8s": ("Kubernetes", "kubernetes"),
    "kubernetes": ("Kubernetes", "kubernetes"),
    "aws": ("AWS", "aws"),
    "amazonwebservices": ("AWS", "aws"),
    "gcp": ("GCP", "gcp"),
    "googlecloud": ("GCP", "gcp"),
    "googlecloudplatform": ("GCP", "gcp"),
    "azure": ("Azure", "azure"),
    "microsoftazure": ("Azure", "azure"),
    "pytorch": ("PyTorch", "pytorch"),
    "torch": ("PyTorch", "pytorch"),
    "tensorflow": ("TensorFlow", "tensorflow"),
    "tf": ("TensorFlow", "tensorflow"),
    "scikitlearn": ("scikit-learn", "scikit-learn"),
    "sklearn": ("scikit-learn", "scikit-learn"),
    "openai": ("OpenAI", "openai"),
    "llm": ("LLMs", "llms"),
    "llms": ("LLMs", "llms"),
    "largelanguagemodels": ("LLMs", "llms"),
    "rag": ("RAG", "rag"),
    "retrievalaugmentedgeneration": ("RAG", "rag"),
    "sql": ("SQL", "sql"),
    "nosql": ("NoSQL", "nosql"),
    "graphql": ("GraphQL", "graphql"),
    "kafka": ("Kafka", "kafka"),
    "apachekafka": ("Kafka", "kafka"),
    "git": ("Git", "git"),
    "github": ("GitHub", "github"),
    "tailwind": ("Tailwind CSS", "tailwind css"),
    "tailwindcss": ("Tailwind CSS", "tailwind css"),
}


def _short_sha256(raw: str) -> str:
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _compact_lookup_key(raw: str) -> str:
    collapsed = _WHITESPACE_RE.sub("", raw.strip().lower())
    return _COMPACT_RE.sub("", collapsed)


class Normalizer:
    """Resolves naming variants and generates deterministic entity and claim IDs."""

    def __init__(
        self,
        skill_aliases: dict[str, tuple[str, str]] | None = None,
        extra_aliases: dict[tuple[EntityType, str], tuple[str, str]] | None = None,
        extractor_version: str | None = None,
    ) -> None:
        self._skill_aliases = dict(DEFAULT_SKILL_ALIASES)
        if skill_aliases:
            for alias, target in skill_aliases.items():
                self._skill_aliases[_compact_lookup_key(alias)] = target

        self._extra_aliases: dict[tuple[EntityType, str], tuple[str, str]] = {}
        if extra_aliases:
            for (etype, alias), target in extra_aliases.items():
                self._extra_aliases[(etype, _compact_lookup_key(alias))] = target

        self.extractor_version = extractor_version or settings.extractor_version

    def normalize_name(self, name: str, entity_type: EntityType) -> tuple[str, str]:
        """Return (canonical_name, normalized_name) for an entity name and type."""
        cleaned = _WHITESPACE_RE.sub(" ", name).strip()
        if entity_type == EntityType.PERSON:
            cleaned = _PERSON_PREFIX_RE.sub("", cleaned).strip()

        compact_key = _compact_lookup_key(cleaned)

        extra_hit = self._extra_aliases.get((entity_type, compact_key))
        if extra_hit is not None:
            return extra_hit

        if entity_type == EntityType.SKILL:
            if cleaned.lower() == ".net":
                return (".NET", "dotnet")
            skill_hit = self._skill_aliases.get(compact_key)
            if skill_hit is not None:
                return skill_hit

        canonical = cleaned.strip(" ,;:")
        normalized = canonical.lower().strip(".,;:")
        return canonical, normalized

    def build_entity_id(
        self,
        entity_type: EntityType,
        normalized_name: str,
        scope_key: str | None = None,
    ) -> str:
        """Generate a stable deterministic ID (scoped for PERSON/PROJECT, global otherwise)."""
        if entity_type in _SCOPED_ENTITY_TYPES:
            if not scope_key or not scope_key.strip():
                raise ValueError(
                    f"scope_key is required to generate deterministic ID for {entity_type.value}."
                )
            seed = f"{scope_key.strip()}:{entity_type.value}:{normalized_name}"
        else:
            seed = f"{entity_type.value}:{normalized_name}"

        return f"{entity_type.value.lower()}-{_short_sha256(seed)}"

    def build_claim_id(
        self,
        chunk_id: str,
        subject_id: str,
        predicate: str,
        object_id: str,
    ) -> str:
        """Generate a stable deterministic ID for a claim anchored to a chunk."""
        seed = f"{chunk_id}|{subject_id}|{predicate}|{object_id}"
        return f"claim-{_short_sha256(seed)}"

    def normalize_entity(
        self,
        name: str,
        entity_type: EntityType,
        scope_key: str | None = None,
    ) -> NormalizedEntity:
        """Canonicalize one entity and generate its stable entity_id."""
        canonical_name, normalized_name = self.normalize_name(name, entity_type)
        entity_id = self.build_entity_id(
            entity_type=entity_type,
            normalized_name=normalized_name,
            scope_key=scope_key,
        )
        raw_trimmed = _WHITESPACE_RE.sub(" ", name).strip()
        aliases = [raw_trimmed] if raw_trimmed and raw_trimmed != canonical_name else []
        return NormalizedEntity(
            entity_id=entity_id,
            canonical_name=canonical_name,
            normalized_name=normalized_name,
            entity_type=entity_type,
            aliases=aliases,
        )

    def normalize_terms(
        self,
        terms: Sequence[str],
        entity_type: EntityType,
    ) -> list[str]:
        """Normalize query-time terms for any entity type using ingestion rules."""
        normalized_list: list[str] = []
        seen: set[str] = set()
        for raw in terms:
            if not raw or not raw.strip():
                continue
            _, norm = self.normalize_name(raw, entity_type)
            if norm and norm not in seen:
                seen.add(norm)
                normalized_list.append(norm)
        return normalized_list

    def normalize_skill_terms(self, skills: Sequence[str]) -> list[str]:
        """Normalize query-time skill strings using the exact ingestion normalization rules."""
        return self.normalize_terms(skills, EntityType.SKILL)

    def normalize_domain_terms(self, domains: Sequence[str]) -> list[str]:
        """Normalize query-time domain strings consistently."""
        return self.normalize_terms(domains, EntityType.DOMAIN)

    def normalize_validation_result(
        self,
        validation: ValidationResult,
        scope_key: str,
    ) -> NormalizedChunkGraph:
        """Normalize all valid entities and claims from one validated chunk."""
        entity_map: dict[str, NormalizedEntity] = {}

        def _register(raw_name: str, etype: EntityType) -> NormalizedEntity:
            norm_entity = self.normalize_entity(
                name=raw_name,
                entity_type=etype,
                scope_key=scope_key,
            )
            existing = entity_map.get(norm_entity.entity_id)
            if existing is None:
                entity_map[norm_entity.entity_id] = norm_entity
                return norm_entity
            for alias in norm_entity.aliases:
                if alias not in existing.aliases:
                    existing.aliases.append(alias)
            return existing

        for ent in validation.valid_entities:
            _register(ent.name, ent.entity_type)

        claim_map: dict[str, NormalizedClaim] = {}
        for claim in validation.valid_claims:
            subj = _register(claim.subject, claim.subject_type)
            obj = _register(claim.object, claim.object_type)
            claim_id = self.build_claim_id(
                chunk_id=validation.chunk_id,
                subject_id=subj.entity_id,
                predicate=claim.predicate.value,
                object_id=obj.entity_id,
            )
            evidence_clean = _WHITESPACE_RE.sub(" ", claim.evidence).strip()
            existing_claim = claim_map.get(claim_id)
            if existing_claim is None or claim.confidence > existing_claim.confidence:
                claim_map[claim_id] = NormalizedClaim(
                    claim_id=claim_id,
                    chunk_id=validation.chunk_id,
                    page_number=validation.page_number,
                    subject_id=subj.entity_id,
                    subject_name=subj.canonical_name,
                    subject_type=subj.entity_type,
                    predicate=claim.predicate,
                    object_id=obj.entity_id,
                    object_name=obj.canonical_name,
                    object_type=obj.entity_type,
                    confidence=claim.confidence,
                    evidence_text=evidence_clean,
                    extractor_version=self.extractor_version,
                    validation_status=ClaimValidationStatus.VALID,
                )

        return NormalizedChunkGraph(
            chunk_id=validation.chunk_id,
            page_number=validation.page_number,
            entities=list(entity_map.values()),
            claims=list(claim_map.values()),
        )

    def normalize_document(
        self,
        doc_id: str,
        source_key: str,
        validation_results: Sequence[ValidationResult],
    ) -> NormalizedDocumentGraph:
        """Normalize and deduplicate entities and claims across all chunks of a document."""
        doc_entities: dict[str, NormalizedEntity] = {}
        doc_claims: dict[str, NormalizedClaim] = {}
        chunk_graphs: list[NormalizedChunkGraph] = []
        rejected_claims: list[RejectedClaim] = []
        candidate_name: str | None = None

        for val in validation_results:
            if not candidate_name and val.candidate_name:
                candidate_name = val.candidate_name
            rejected_claims.extend(val.rejected_claims)

            chunk_graph = self.normalize_validation_result(
                validation=val,
                scope_key=source_key,
            )
            chunk_graphs.append(chunk_graph)

            for ent in chunk_graph.entities:
                existing_ent = doc_entities.get(ent.entity_id)
                if existing_ent is None:
                    doc_entities[ent.entity_id] = ent.model_copy(deep=True)
                else:
                    for alias in ent.aliases:
                        if alias not in existing_ent.aliases:
                            existing_ent.aliases.append(alias)

            for cl in chunk_graph.claims:
                existing_cl = doc_claims.get(cl.claim_id)
                if existing_cl is None or cl.confidence > existing_cl.confidence:
                    doc_claims[cl.claim_id] = cl

        if candidate_name:
            candidate_name, _ = self.normalize_name(candidate_name, EntityType.PERSON)

        return NormalizedDocumentGraph(
            doc_id=doc_id,
            source_key=source_key,
            candidate_name=candidate_name,
            entities=list(doc_entities.values()),
            claims=list(doc_claims.values()),
            chunk_graphs=chunk_graphs,
            rejected_claims_count=len(rejected_claims),
            rejected_claims=rejected_claims,
        )
