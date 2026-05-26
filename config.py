"""Global application settings."""
from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

_ENV_PATH = Path(__file__).resolve().parent / ".env"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(_ENV_PATH),
        env_file_encoding="utf-8-sig",
        extra="ignore",
    )

    ark_api_key: str = Field(default="", alias="ARK_API_KEY")
    ark_base_url: str = Field(
        default="https://ark.cn-beijing.volces.com/api/v3", alias="ARK_BASE_URL"
    )
    ark_endpoint_id: str = Field(default="", alias="ARK_ENDPOINT_ID")

    deepseek_api_key: str = Field(default="", alias="DEEPSEEK_API_KEY")
    deepseek_base_url: str = Field(default="https://api.deepseek.com", alias="DEEPSEEK_BASE_URL")
    deepseek_model: str = Field(default="deepseek-chat", alias="DEEPSEEK_MODEL")

    max_concurrent_requests: int = Field(default=64, alias="MAX_CONCURRENT_REQUESTS")
    max_concurrent_ocr: int = Field(default=8, alias="MAX_CONCURRENT_OCR")
    max_concurrent_llm: int = Field(default=16, alias="MAX_CONCURRENT_LLM")
    http_timeout: float = Field(default=60.0, alias="HTTP_TIMEOUT")

    mock_mode: bool = Field(default=False, alias="MOCK_MODE")


@lru_cache
def get_settings() -> Settings:
    return Settings()
