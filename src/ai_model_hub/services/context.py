from ai_model_hub.config import Mode
from ai_model_hub.core.models import Message, ModelRequest
from ai_model_hub.db.repository import Conversation


class ContextTooLargeError(ValueError):
    pass


class ContextBuilder:
    def __init__(self, max_messages: int, max_chars: int, max_input_tokens: int | None = None):
        if max_messages < 0 or max_chars <= 0:
            raise ValueError("Некорректные ограничения контекста")
        self.max_messages = max_messages
        self.max_chars = max_chars
        self.max_input_tokens = max_input_tokens

    @staticmethod
    def estimate_chars(length: int) -> int:
        return (length + 3) // 4

    def build(self, conversation: Conversation, history: tuple[Message, ...],
              user_text: str) -> ModelRequest:
        system = Message("system", conversation.system_prompt) if conversation.system_prompt else None
        mandatory_size = len(user_text) + (len(system.content) if system else 0)
        if mandatory_size > self.max_chars or (self.max_input_tokens is not None and
                                               self.estimate_chars(mandatory_size) > self.max_input_tokens):
            raise ContextTooLargeError("Системный промпт и запрос превышают размер контекста")
        selected = list(history)
        while selected and (len(selected) > self.max_messages or
                            mandatory_size + sum(len(item.content) for item in selected) > self.max_chars or
                            (self.max_input_tokens is not None and self.estimate_chars(
                                mandatory_size + sum(len(item.content) for item in selected)) > self.max_input_tokens)):
            if len(selected) >= 2 and selected[0].role == "user" and selected[1].role == "assistant":
                del selected[:2]
            else:
                del selected[0]
        messages = ([system] if system else []) + selected + [Message("user", user_text)]
        return ModelRequest(tuple(messages), conversation.mode)
