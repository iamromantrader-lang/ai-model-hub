from uuid import uuid4

from ai_model_hub.config import Mode, Settings
from ai_model_hub.core.models import Message, ModelResponse
from ai_model_hub.core.provider import AIProvider
from ai_model_hub.db.repository import Conversation, ConversationRepository
from ai_model_hub.services.context import ContextBuilder
from ai_model_hub.services.provider_selection import select_provider


class ConversationService:
    def __init__(self, repository: ConversationRepository, settings: Settings,
                 provider_factory=select_provider):
        self.repository = repository
        self.settings = settings
        self.provider_factory = provider_factory
        self.context = ContextBuilder(settings.context_max_messages, settings.context_max_chars)

    def create(self, title: str, system_prompt: str = "", mode: Mode = Mode.THINKING) -> Conversation:
        return self.repository.create(title, mode, system_prompt)

    def list(self, include_archived: bool = False) -> list[Conversation]:
        return self.repository.list(include_archived)

    def open(self, identifier: str) -> Conversation:
        return self.repository.get(identifier)

    def rename(self, identifier: str, title: str) -> Conversation:
        return self.repository.update(identifier, title=title)

    def archive(self, identifier: str) -> Conversation:
        return self.repository.update(identifier, archived=True)

    def restore(self, identifier: str) -> Conversation:
        return self.repository.update(identifier, archived=False)

    def change_mode(self, identifier: str, mode: Mode) -> Conversation:
        return self.repository.update(identifier, mode=mode)

    def delete(self, identifier: str) -> None:
        self.repository.delete(identifier)

    def history(self, identifier: str) -> tuple[Message, ...]:
        return self.repository.history(identifier)

    def send(self, identifier: str, user_text: str, request_id: str | None = None) -> ModelResponse | None:
        request_id = request_id or str(uuid4())
        if self.repository.saved_response(request_id, identifier):
            return None
        conversation = self.repository.get(identifier)
        request = self.context.build(conversation, self.repository.history(identifier), user_text)
        provider: AIProvider = self.provider_factory(conversation.mode, self.settings)
        try:
            response = provider.generate(request)
        finally:
            provider.close()
        provider_name = "anthropic" if conversation.mode == Mode.THINKING else "openai"
        self.repository.save_exchange(identifier, request_id, user_text, response, provider_name)
        return response
