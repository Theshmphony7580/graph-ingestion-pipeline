from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    graph_database_path: str = "storage/graphflow.lbdb"
    upload_dir: str = "storage/uploads"
    max_upload_size_bytes: int = 50 * 1024 * 1024
    chunk_size: int = 1000
    chunk_overlap: int = 200

    llm_provider: str = "groq"
    llm_model: str = "openai/gpt-oss-120b"
    llm_temperature: float = 0.0
    llm_max_tokens: int | None = 2048
    llm_reasoning_effort: str | None = None
    llm_structured_method: str | None = None
    llm_structured_strict: bool = True
    llm_max_retries: int = 2
    llm_retry_base_seconds: float = 2.0
    llm_retry_max_wait_seconds: float = 30.0
    groq_api_key: str | None = None
    extractor_version: str = "resume-extractor-v1"
    min_claim_confidence: float = 0.5
    evidence_fuzzy_threshold: float = 0.8


settings = Settings()
