from ai_model_hub.api.anthropic_adapter import AnthropicAdapter
from ai_model_hub.api.openai_adapter import OpenAIAdapter
from ai_model_hub.config import Mode, Settings
from ai_model_hub.core.provider import AIProvider


def select_provider(mode: Mode, settings: Settings) -> AIProvider:
    if mode == Mode.THINKING:
        return AnthropicAdapter(settings)
    if mode in (Mode.NORMAL, Mode.STANDARD):
        return OpenAIAdapter(settings)
    raise ValueError("Недопустимый режим работы")


def parse_mode(value: str) -> Mode:
    normalized = value.strip().lower()
    if normalized == "":
        return Mode.THINKING
    if normalized in ("normal", "standard"):
        return Mode.NORMAL
    raise ValueError("Выберите Enter для thinking или normal для обычной модели")
