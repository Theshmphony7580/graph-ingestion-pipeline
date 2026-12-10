from collections.abc import Sequence
from importlib import import_module
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable

from app.core.config import settings
from app.schemas.documents import DocumentChunk
from app.schemas.entities import EntityType, ExtractedEntity, ExtractionResult, PredicateType

_PROVIDER_SPECS: dict[str, tuple[str, str, str]] = {
    "google_genai": ("langchain_google_genai", "ChatGoogleGenerativeAI", "langchain-google-genai"),
    "openai": ("langchain_openai", "ChatOpenAI", "langchain-openai"),
    "anthropic": ("langchain_anthropic", "ChatAnthropic", "langchain-anthropic"),
    "ollama": ("langchain_ollama", "ChatOllama", "langchain-ollama"),
}

_IMPLICIT_SUBJECT_ALIASES = frozenset({"i", "me", "my", "myself", "candidate", "the candidate", "applicant"})

_SYSTEM_PROMPT = """You are an information extraction engine for a resume knowledge graph.
Extract structured entities and factual claims strictly grounded in the provided resume text chunk.

Allowed entity_type values:
- PERSON: The resume owner / candidate.
- SKILL: Programming language, framework, library, database, cloud service, tool, or technical skill.
- PROJECT: Specific project, product, system, or application built by the candidate.
- ORGANIZATION: Company, employer, university, lab, or open-source organization.
- ROLE: Job title, internship title, or academic degree.
- DOMAIN: Technical specialization or problem domain (e.g., Distributed Systems, RAG, Backend Engineering).

Allowed (subject_type, predicate, object_type) relationships:
- (PERSON, HAS_SKILL, SKILL)
- (PERSON, BUILT, PROJECT)
- (PROJECT, USES_TECH, SKILL)
- (PERSON, WORKED_AT, ORGANIZATION)
- (PERSON, HELD_ROLE, ROLE)
- (PROJECT, DELIVERED_FOR, ORGANIZATION)
- (PERSON, SPECIALIZES_IN, DOMAIN)
- (PROJECT, SPECIALIZES_IN, DOMAIN)

Rules:
1. Only extract facts explicitly supported by the text chunk.
2. For every claim, `evidence` MUST be a verbatim quote copied from the chunk text.
3. If the chunk omits the candidate's name (e.g., bullet points on later pages), use the Known Candidate Anchor as the PERSON subject when describing their work or skills.
4. Set `candidate_name` when the candidate's full name appears in the chunk.
5. Link technologies used inside a project via (PROJECT, USES_TECH, SKILL) in addition to (PERSON, BUILT, PROJECT) so applied skills are traceable."""

_HUMAN_PROMPT = """Known Candidate Anchor: {candidate_anchor}
Page Number: {page_number}

Resume Chunk:
{chunk_text}"""

EXTRACTION_PROMPT = ChatPromptTemplate.from_messages([
    ("system", _SYSTEM_PROMPT),
    ("human", _HUMAN_PROMPT),
])


def create_chat_model(
    provider: str | None = None,
    model: str | None = None,
    temperature: float | None = None,
) -> BaseChatModel:
    """Instantiate a LangChain BaseChatModel from configured provider settings."""
    resolved_provider = (provider or settings.llm_provider).strip().lower()
    resolved_model = model or settings.llm_model
    resolved_temperature = (
        settings.llm_temperature if temperature is None else temperature
    )

    spec = _PROVIDER_SPECS.get(resolved_provider)
    if spec is None:
        supported = ", ".join(sorted(_PROVIDER_SPECS))
        raise ValueError(
            f"Unsupported llm_provider '{resolved_provider}'. Supported providers: {supported}."
        )

    module_name, class_name, package_name = spec
    try:
        module = import_module(module_name)
    except ImportError as exc:
        raise RuntimeError(
            f"Provider package '{package_name}' is not installed. Run `uv add {package_name}` to use '{resolved_provider}'."
        ) from exc

    model_cls = getattr(module, class_name)
    return model_cls(model=resolved_model, temperature=resolved_temperature)


def _apply_candidate_anchor(
    result: ExtractionResult,
    candidate_anchor: str | None,
) -> ExtractionResult:
    """Resolve implicit first-person or generic candidate subjects to the known candidate name."""
    anchor = (result.candidate_name or candidate_anchor or "").strip()
    if not anchor:
        return result

    entities = list(result.entities)
    has_anchor_person = any(
        e.entity_type == EntityType.PERSON and e.name.strip().lower() == anchor.lower()
        for e in entities
    )

    resolved_claims = []
    used_anchor = False
    for claim in result.claims:
        subj = claim.subject.strip()
        if (
            claim.subject_type == EntityType.PERSON
            and subj.lower() in _IMPLICIT_SUBJECT_ALIASES
        ):
            claim = claim.model_copy(update={"subject": anchor})
            used_anchor = True
        elif (
            claim.subject_type == EntityType.PERSON
            and subj.lower() == anchor.lower()
        ):
            used_anchor = True
        resolved_claims.append(claim)

    filtered_entities = [
        e
        for e in entities
        if not (
            e.entity_type == EntityType.PERSON
            and e.name.strip().lower() in _IMPLICIT_SUBJECT_ALIASES
        )
    ]
    if used_anchor and not has_anchor_person:
        filtered_entities.insert(0, ExtractedEntity(name=anchor, entity_type=EntityType.PERSON))

    return ExtractionResult(
        candidate_name=result.candidate_name or candidate_anchor,
        entities=filtered_entities,
        claims=resolved_claims,
    )


class EntityExtractor:
    """Extracts resume entities and claims per chunk using a LangChain structured LLM."""

    def __init__(
        self,
        llm: BaseChatModel | Runnable[Any, Any] | None = None,
        structured_chain: Runnable[dict[str, Any], Any] | None = None,
    ) -> None:
        self._llm = llm
        self._structured_chain = structured_chain

    def _get_chain(self) -> Runnable[dict[str, Any], Any]:
        if self._structured_chain is not None:
            return self._structured_chain

        model = self._llm if self._llm is not None else create_chat_model()
        if hasattr(model, "with_structured_output"):
            structured_llm = model.with_structured_output(ExtractionResult)
            self._structured_chain = EXTRACTION_PROMPT | structured_llm
        else:
            self._structured_chain = EXTRACTION_PROMPT | model
        return self._structured_chain

    def extract_chunk(
        self,
        chunk: DocumentChunk,
        candidate_anchor: str | None = None,
    ) -> ExtractionResult:
        """Extract entities and claims from one DocumentChunk."""
        if not chunk.content or not chunk.content.strip():
            return ExtractionResult(candidate_name=candidate_anchor)

        chain = self._get_chain()
        raw_output = chain.invoke({
            "candidate_anchor": candidate_anchor or "Unknown",
            "page_number": chunk.page_number,
            "chunk_text": chunk.content,
        })

        if isinstance(raw_output, ExtractionResult):
            parsed = raw_output
        elif isinstance(raw_output, dict):
            parsed = ExtractionResult.model_validate(raw_output)
        else:
            parsed = ExtractionResult.model_validate(raw_output, from_attributes=True)

        return _apply_candidate_anchor(parsed, candidate_anchor=candidate_anchor)

    def extract_document_chunks(
        self,
        chunks: Sequence[DocumentChunk],
        candidate_hint: str | None = None,
    ) -> list[tuple[DocumentChunk, ExtractionResult]]:
        """Extract all chunks of a resume sequentially, propagating candidate identity."""
        ordered_chunks = sorted(chunks, key=lambda c: c.chunk_index)
        active_candidate = candidate_hint
        results: list[tuple[DocumentChunk, ExtractionResult]] = []

        for chunk in ordered_chunks:
            extracted = self.extract_chunk(chunk, candidate_anchor=active_candidate)
            if extracted.candidate_name and not active_candidate:
                active_candidate = extracted.candidate_name.strip()
            results.append((chunk, extracted))

        return results
