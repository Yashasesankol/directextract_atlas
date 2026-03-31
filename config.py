"""Settings for DirectExtractAPI."""

from pydantic_settings import BaseSettings
from typing import List


class Settings(BaseSettings):
    APP_NAME: str = "DirectExtractAPI"
    DEBUG: bool = True
    HOST: str = "0.0.0.0"
    PORT: int = 8001
    CORS_ORIGINS: str = "*"

    # ── Azure OpenAI ──────────────────────────────────────
    AZURE_OPENAI_KEY: str = ""
    AZURE_OPENAI_ENDPOINT: str = ""
    AZURE_OPENAI_DEPLOYMENT: str = "AzureAI4.1NextGen"
    AZURE_OPENAI_API_VERSION: str = "2024-02-15-preview"

    DEFAULT_TEMPERATURE: float = 0.0
    DEFAULT_MAX_TOKENS: int = 4096

    @property
    def cors_origins_list(self) -> List[str]:
        return [o.strip() for o in self.CORS_ORIGINS.split(",")]

    class Config:
        case_sensitive = True
        env_file = ".env"
        extra = "ignore"


settings = Settings()
