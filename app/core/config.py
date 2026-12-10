from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    graph_database_path: str = "storage/graphflow.lbdb"
    upload_dir: str = "storage/uploads"
    max_upload_size_bytes: int = 50 * 1024 * 1024
    chunk_size: int = 1000
    chunk_overlap: int = 200

    llm_provider: str = "google_genai"
    llm_model: str = "gemini-2.5-flash"
    llm_temperature: float = 0.0
    extractor_version: str = "resume-extractor-v1"
    min_claim_confidence: float = 0.5
    evidence_fuzzy_threshold: float = 0.8


settings = Settings()
