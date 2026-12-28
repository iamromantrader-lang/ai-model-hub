from ai_model_hub.config import Mode
from ai_model_hub.core.models import Message, ModelRequest, ModelResponse
from ai_model_hub.core.provider import AIProvider


class ChatService:
    def __init__(self, provider: AIProvider):
        self.provider = provider

    def reply(
        self, user_text: str, *, system_prompt: str | None = None,
        history: tuple[Message, ...] = (), mode: Mode = Mode.THINKING,
    ) -> ModelResponse:
        messages = []
        if system_prompt is not None:
            messages.append(Message("system", system_prompt))
        messages.extend(history)
        messages.append(Message("user", user_text))
        return self.provider.generate(ModelRequest(tuple(messages), mode))
