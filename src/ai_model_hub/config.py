import os
from enum import StrEnum
from pathlib import Path

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator


class Mode(StrEnum):
    STANDARD = "standard"
    NORMAL = "normal"
    THINKING = "thinking"


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    proxyapi_api_key: SecretStr = SecretStr("")
    openai_base_url: str = ""
    anthropic_base_url: str = ""
    anthropic_api_key: SecretStr = SecretStr("")
    standard_model: str = ""
    thinking_model: str = ""
    default_mode: Mode = Mode.THINKING
    request_timeout: float = Field(default=30, gt=0)
    max_output_tokens: int = Field(default=2048, gt=0)
    thinking_budget_tokens: int = Field(default=1024, gt=0)
    sqlite_path: Path = Path("ai_model_hub.db")
    context_max_messages: int = Field(default=40, ge=0)
    context_max_chars: int = Field(default=20000, gt=0)
    context_max_input_tokens: int | None = Field(default=None, gt=0)
    tariff_file: Path = Path("tariffs.json")
    log_level: str = "INFO"

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, value: str) -> str:
        if value.upper() not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ValueError("Недопустимый уровень логирования")
        return value.upper()

    def require_provider(self, mode: Mode) -> None:
        address = self.anthropic_base_url if mode == Mode.THINKING else self.openai_base_url
        model = self.thinking_model if mode == Mode.THINKING else self.standard_model
        key = self.anthropic_api_key if mode == Mode.THINKING else self.proxyapi_api_key
        if not key.get_secret_value() or not address or not model:
            raise ValueError("Не заполнена конфигурация поставщика для выбранного режима")


def load_settings(env_file: Path | None = None, overrides: dict | None = None) -> Settings:
    values = {}
    if env_file is not None:
        values.update({key.lower(): value for key, value in dotenv_values(env_file).items() if value is not None})
    values.update({key.lower(): value for key, value in os.environ.items() if key.lower() in Settings.model_fields})
    values.update(overrides or {})
    return Settings.model_validate(values)
