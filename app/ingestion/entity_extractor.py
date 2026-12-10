from collections.abc import Callable, Sequence
from importlib import import_module
import inspect
import logging
import re
import time
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from langchain_core.utils.function_calling import convert_to_json_schema
from pydantic import BaseModel, ValidationError

from app.core.config import settings
from app.schemas.documents import DocumentChunk
from app.schemas.entities import EntityType, ExtractedClaim, ExtractedEntity, ExtractionResult

logger = logging.getLogger(__name__)

_PROVIDER_SPECS: dict[str, tuple[str, str, str]] = {
    "groq": ("langchain_groq", "ChatGroq", "langchain-groq"),
    "google_genai": ("langchain_google_genai", "ChatGoogleGenerativeAI", "langchain-google-genai"),
    "openai": ("langchain_openai", "ChatOpenAI", "langchain-openai"),
    "anthropic": ("langchain_anthropic", "ChatAnthropic", "langchain-anthropic"),
    "ollama": ("langchain_ollama", "ChatOllama", "langchain-ollama"),
}

_IMPLICIT_SUBJECT_ALIASES = frozenset({"i", "me", "my", "myself", "candidate", "the candidate", "applicant"})
_STRICT_JSON_SCHEMA_MODELS = frozenset({"openai/gpt-oss-20b", "openai/gpt-oss-120b"})
_GPT_OSS_REASONING_EFFORTS = frozenset({"low", "medium", "high"})
_STRICT_UNSUPPORTED_SCHEMA_KEYS = frozenset({"default", "minLength", "maxLength", "minimum", "maximum"})
_RETRY_AFTER_RE = re.compile(r"try again in\s+([0-9]+(?:\.[0-9]+)?)\s*s", re.IGNORECASE)
_LIMIT_REQUESTED_RE = re.compile(r"Limit\s+(\d+).*?Requested\s+(\d+)", re.IGNORECASE)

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
4. Set `candidate_name` when the candidate's full name appears in the chunk (otherwise null).
5. Link technologies used inside a project via (PROJECT, USES_TECH, SKILL) in addition to (PERSON, BUILT, PROJECT) so applied skills are traceable.
6. Return ONLY a valid JSON object matching this exact structure (no markdown or commentary):
{{
  "candidate_name": "Full Name or null",
  "entities": [
    {{"name": "Entity Name", "entity_type": "PERSON|SKILL|PROJECT|ORGANIZATION|ROLE|DOMAIN"}}
  ],
  "claims": [
    {{
      "subject": "Subject Name",
      "subject_type": "PERSON|PROJECT",
      "predicate": "HAS_SKILL|BUILT|USES_TECH|WORKED_AT|HELD_ROLE|DELIVERED_FOR|SPECIALIZES_IN",
      "object": "Object Name",
      "object_type": "SKILL|PROJECT|ORGANIZATION|ROLE|DOMAIN",
      "evidence": "exact quote from chunk",
      "confidence": 0.9
    }}
  ]
}}"""

_HUMAN_PROMPT = """Known Candidate Anchor: {candidate_anchor}
Page Number: {page_number}

Resume Chunk:
{chunk_text}"""

EXTRACTION_PROMPT = ChatPromptTemplate.from_messages([
    ("system", _SYSTEM_PROMPT),
    ("human", _HUMAN_PROMPT),
])


class LLMExtractionError(RuntimeError):
    """Raised when the configured LLM fails to extract structured entities/claims."""

    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.status_code = status_code


class LLMRateLimitError(LLMExtractionError):
    """Raised when the LLM provider enforces a token or request rate limit (HTTP 429)."""

    def __init__(
        self,
        message: str,
        retry_after_seconds: float | None = None,
    ) -> None:
        super().__init__(message, status_code=429)
        self.retry_after_seconds = retry_after_seconds


def _parse_llm_error(exc: Exception) -> tuple[int, str, float | None, bool]:
    """Extract (status_code, clean_message, retry_after_seconds, is_permanent_limit)."""
    status_code = getattr(exc, "status_code", None)
    if not isinstance(status_code, int):
        response = getattr(exc, "response", None)
        status_code = getattr(response, "status_code", None)

    clean_message = str(exc)
    body = getattr(exc, "body", None)
    if isinstance(body, dict) and isinstance(body.get("error"), dict):
        err = body["error"]
        err_msg = err.get("message")
        if err_msg:
            clean_message = str(err_msg)
        failed_gen = err.get("failed_generation")
        if failed_gen:
            snippet = str(failed_gen).replace("\n", " ")[:400]
            clean_message = f"{clean_message} | failed_generation={snippet}"

    if status_code is None:
        lowered = clean_message.lower()
        if "429" in lowered or "rate_limit" in lowered or "rate limit" in lowered:
            status_code = 429
        elif "401" in lowered or "invalid_api_key" in lowered or "authentication" in lowered:
            status_code = 401
        else:
            status_code = 502

    retry_after: float | None = None
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is not None:
        raw_header = headers.get("retry-after")
        if raw_header is not None:
            try:
                retry_after = float(raw_header)
            except (TypeError, ValueError):
                pass
    if retry_after is None:
        match = _RETRY_AFTER_RE.search(clean_message)
        if match:
            retry_after = float(match.group(1))

    is_permanent = False
    if status_code == 429:
        lowered = clean_message.lower()
        if "exceed the enforced limit" in lowered:
            is_permanent = True
        elif "used " not in lowered:
            lim_match = _LIMIT_REQUESTED_RE.search(clean_message)
            if lim_match and int(lim_match.group(2)) > int(lim_match.group(1)):
                is_permanent = True

    return status_code, clean_message, retry_after, is_permanent


def create_chat_model(
    provider: str | None = None,
    model: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    reasoning_effort: str | None = None,
    api_key: str | None = None,
) -> BaseChatModel:
    """Instantiate a LangChain BaseChatModel from configured provider settings."""
    resolved_provider = (provider or settings.llm_provider).strip().lower()
    resolved_model = model or settings.llm_model
    resolved_temperature = (
        settings.llm_temperature if temperature is None else temperature
    )
    resolved_max_tokens = (
        settings.llm_max_tokens if max_tokens is None else max_tokens
    )
    resolved_reasoning_effort = (
        settings.llm_reasoning_effort if reasoning_effort is None else reasoning_effort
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
    kwargs: dict[str, Any] = {
        "model": resolved_model,
        "temperature": resolved_temperature,
    }
    if resolved_max_tokens is not None:
        kwargs["max_tokens"] = resolved_max_tokens

    if resolved_provider == "groq":
        # Let EntityExtractor handle rate-limit detection and bounded backoff cleanly.
        kwargs["max_retries"] = 0
        lower_model = resolved_model.lower()
        if "gpt-oss" in lower_model:
            effort = (resolved_reasoning_effort or "low").strip().lower()
            if effort not in _GPT_OSS_REASONING_EFFORTS:
                valid = ", ".join(sorted(_GPT_OSS_REASONING_EFFORTS))
                raise ValueError(
                    f"Invalid reasoning_effort '{effort}' for '{resolved_model}'. Must be one of: {valid}."
                )
            # Note: Groq rejects `reasoning_format` on gpt-oss models; only set reasoning_effort.
            kwargs["reasoning_effort"] = effort
        elif "qwen" in lower_model:
            # Disable verbose <think> tokens on Groq Qwen3 models to stay within OTPM budgets.
            kwargs["reasoning_effort"] = resolved_reasoning_effort or "none"
        elif resolved_reasoning_effort is not None:
            kwargs["reasoning_effort"] = resolved_reasoning_effort

        resolved_api_key = api_key if api_key is not None else settings.groq_api_key
        if resolved_api_key:
            kwargs["api_key"] = resolved_api_key
    elif api_key:
        kwargs["api_key"] = api_key

    return model_cls(**kwargs)


def _build_strict_json_schema(model_cls: type[BaseModel]) -> dict[str, Any]:
    """Generate a Groq strict-mode compliant JSON Schema (without minLength/minimum/default)."""
    raw_schema = convert_to_json_schema(model_cls, strict=True)

    def _strip(node: Any) -> Any:
        if isinstance(node, dict):
            return {
                key: _strip(val)
                for key, val in node.items()
                if key not in _STRICT_UNSUPPORTED_SCHEMA_KEYS
            }
        if isinstance(node, list):
            return [_strip(item) for item in node]
        return node

    cleaned = _strip(raw_schema)
    cleaned.setdefault("title", model_cls.__name__)
    return cleaned


def _sanitize_raw_extraction_dict(raw: dict[str, Any]) -> ExtractionResult:
    """Validate extracted items individually so one malformed item does not fail the chunk."""
    raw_candidate = raw.get("candidate_name")
    candidate_name = raw_candidate.strip() if isinstance(raw_candidate, str) and raw_candidate.strip() else None

    entities: list[ExtractedEntity] = []
    for idx, item in enumerate(raw.get("entities") or []):
        try:
            entities.append(ExtractedEntity.model_validate(item))
        except ValidationError as exc:
            logger.warning("Skipping invalid extracted entity[%d]: %s", idx, exc.errors()[0]["msg"])

    claims: list[ExtractedClaim] = []
    for idx, item in enumerate(raw.get("claims") or []):
        try:
            claims.append(ExtractedClaim.model_validate(item))
        except ValidationError as exc:
            logger.warning("Skipping invalid extracted claim[%d]: %s", idx, exc.errors()[0]["msg"])

    return ExtractionResult(
        candidate_name=candidate_name,
        entities=entities,
        claims=claims,
    )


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
        structured_method: str | None = None,
        max_retries: int | None = None,
        retry_base_seconds: float | None = None,
        retry_max_wait_seconds: float | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._llm = llm
        self._structured_chain = structured_chain
        self._structured_method = structured_method
        self.max_retries = (
            settings.llm_max_retries if max_retries is None else max_retries
        )
        self.retry_base_seconds = (
            settings.llm_retry_base_seconds
            if retry_base_seconds is None
            else retry_base_seconds
        )
        self.retry_max_wait_seconds = (
            settings.llm_retry_max_wait_seconds
            if retry_max_wait_seconds is None
            else retry_max_wait_seconds
        )
        self._sleep_fn = sleep_fn

    @staticmethod
    def _bind_structured_output(
        model: Any,
        method: str | None,
        strict: bool | None = None,
    ) -> Runnable[dict[str, Any], Any]:
        if not hasattr(model, "with_structured_output"):
            return EXTRACTION_PROMPT | model

        sig = inspect.signature(model.with_structured_output)
        model_name = getattr(model, "model_name", "")
        use_strict = (
            settings.llm_structured_strict if strict is None else strict
        ) and (model_name in _STRICT_JSON_SCHEMA_MODELS)

        kwargs: dict[str, Any] = {}
        if method and "method" in sig.parameters:
            kwargs["method"] = method
        if method == "json_schema" and "strict" in sig.parameters and use_strict:
            kwargs["strict"] = True

        # Use a cleaned dict schema on Groq json_schema/json_mode so unsupported strict
        # keywords (minLength/minimum/default) are omitted and item validation stays tolerant.
        if type(model).__name__ == "ChatGroq" and method in {"json_schema", "json_mode"}:
            schema: Any = _build_strict_json_schema(ExtractionResult)
        else:
            schema = ExtractionResult

        structured_llm = model.with_structured_output(schema, **kwargs)
        return EXTRACTION_PROMPT | structured_llm

    def _resolve_structured_method(self, model: Any) -> str | None:
        if self._structured_method is not None:
            return self._structured_method
        if settings.llm_structured_method is not None:
            return settings.llm_structured_method
        if type(model).__name__ == "ChatGroq":
            model_name = getattr(model, "model_name", "")
            if model_name in _STRICT_JSON_SCHEMA_MODELS:
                return "json_schema"
            return "json_mode"
        return None

    def _get_chain(self) -> Runnable[dict[str, Any], Any]:
        if self._structured_chain is not None:
            return self._structured_chain

        model = self._llm if self._llm is not None else create_chat_model()
        self._llm = model
        method = self._resolve_structured_method(model)
        self._structured_chain = self._bind_structured_output(model, method=method)
        return self._structured_chain

    def _invoke_with_retry(
        self,
        chain: Runnable[dict[str, Any], Any],
        chunk: DocumentChunk,
        candidate_anchor: str | None,
    ) -> Any:
        payload = {
            "candidate_anchor": candidate_anchor or "Unknown",
            "page_number": chunk.page_number,
            "chunk_text": chunk.content,
        }
        model_label = getattr(self._llm, "model_name", None) or settings.llm_model
        active_chain = chain
        fell_back_to_json_mode = False

        for attempt in range(self.max_retries + 1):
            try:
                return active_chain.invoke(payload)
            except Exception as exc:
                status_code, clean_msg, retry_after, is_permanent = _parse_llm_error(exc)

                if (
                    status_code == 400
                    and not fell_back_to_json_mode
                    and any(
                        token in clean_msg.lower()
                        for token in ("failed to call a function", "invalid schema", "json_schema")
                    )
                    and self._llm is not None
                    and hasattr(self._llm, "with_structured_output")
                ):
                    sig = inspect.signature(self._llm.with_structured_output)
                    if "method" in sig.parameters:
                        logger.warning(
                            "Structured mode rejected on chunk=%s (model=%s); falling back to json_mode: %s",
                            chunk.chunk_id,
                            model_label,
                            clean_msg,
                        )
                        fell_back_to_json_mode = True
                        active_chain = self._bind_structured_output(
                            self._llm, method="json_mode", strict=False
                        )
                        self._structured_chain = active_chain
                        continue

                if status_code == 429 and not is_permanent and attempt < self.max_retries:
                    delay = min(
                        retry_after if retry_after is not None else self.retry_base_seconds * (2**attempt),
                        self.retry_max_wait_seconds,
                    )
                    logger.warning(
                        "LLM rate limit on chunk=%s (page=%s, model=%s); retrying in %.2fs (attempt %d/%d): %s",
                        chunk.chunk_id,
                        chunk.page_number,
                        model_label,
                        delay,
                        attempt + 1,
                        self.max_retries,
                        clean_msg,
                    )
                    self._sleep_fn(delay)
                    continue

                logger.error(
                    "LLM extraction failed [chunk=%s, page=%s, model=%s, status=%s]: %s",
                    chunk.chunk_id,
                    chunk.page_number,
                    model_label,
                    status_code,
                    clean_msg,
                )
                if status_code == 429:
                    raise LLMRateLimitError(clean_msg, retry_after_seconds=retry_after) from exc
                raise LLMExtractionError(clean_msg, status_code=status_code) from exc

    def extract_chunk(
        self,
        chunk: DocumentChunk,
        candidate_anchor: str | None = None,
    ) -> ExtractionResult:
        """Extract entities and claims from one DocumentChunk."""
        if not chunk.content or not chunk.content.strip():
            return ExtractionResult(candidate_name=candidate_anchor)

        chain = self._get_chain()
        raw_output = self._invoke_with_retry(
            chain=chain,
            chunk=chunk,
            candidate_anchor=candidate_anchor,
        )

        if isinstance(raw_output, ExtractionResult):
            parsed = raw_output
        elif isinstance(raw_output, dict):
            parsed = _sanitize_raw_extraction_dict(raw_output)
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
        total = len(ordered_chunks)

        for idx, chunk in enumerate(ordered_chunks, start=1):
            logger.info(
                "Extracting chunk %d/%d [chunk=%s, page=%s, chars=%d]",
                idx,
                total,
                chunk.chunk_id,
                chunk.page_number,
                chunk.char_count,
            )
            extracted = self.extract_chunk(chunk, candidate_anchor=active_candidate)
            if extracted.candidate_name and not active_candidate:
                active_candidate = extracted.candidate_name.strip()
            results.append((chunk, extracted))

        return results
