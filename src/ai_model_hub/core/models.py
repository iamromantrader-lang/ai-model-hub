from dataclasses import dataclass
from typing import Literal

from ai_model_hub.config import Mode


@dataclass(frozen=True)
class Message:
    role: Literal["system", "user", "assistant"]
    content: str


@dataclass(frozen=True)
class ModelRequest:
    messages: tuple[Message, ...]
    mode: Mode = Mode.THINKING


@dataclass(frozen=True)
class TokenUsage:
    input_tokens: int | None = None
    output_tokens: int | None = None
    reasoning_tokens: int | None = None
    total_tokens: int | None = None
    cache_creation_tokens: int | None = None
    cache_read_tokens: int | None = None


@dataclass(frozen=True)
class ModelResponse:
    text: str
    model_id: str
    finish_reason: str | None = None
    reasoning_blocks: tuple[str, ...] | None = None
    usage: TokenUsage | None = None
