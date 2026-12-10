from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    graph_database_path: str = "storage/graphflow.lbdb"
    upload_dir: str = "storage/uploads"
    max_upload_size_bytes: int = 50 * 1024 * 1024
    chunk_size: int = 1000
    chunk_overlap: int = 200


settings = Settings()
