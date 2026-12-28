from typing import Protocol

from ai_model_hub.core.models import ModelRequest, ModelResponse


class AIProvider(Protocol):
    def generate(self, request: ModelRequest) -> ModelResponse: ...

    def close(self) -> None: ...
