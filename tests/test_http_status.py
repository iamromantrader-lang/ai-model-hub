from unittest.mock import Mock

import anthropic
import httpx
import openai
import pytest

from ai_model_hub.api.anthropic_adapter import AnthropicAdapter
from ai_model_hub.api.openai_adapter import OpenAIAdapter, ProviderError
from ai_model_hub.config import Mode, Settings
from ai_model_hub.core.models import Message, ModelRequest


@pytest.mark.parametrize("status, description", [
    (400, "Некорректный запрос к поставщику"),
    (401, "Ошибка авторизации поставщика"),
    (402, "Требуется оплата или пополнение баланса"),
    (403, "Доступ запрещён"),
    (404, "Ресурс или модель не найдены"),
    (429, "Превышен лимит запросов"),
    (500, "Ошибка сервера поставщика"),
    (503, "Ошибка сервера поставщика"),
    (418, "Ошибка ответа поставщика"),
])
@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_http_status_is_safe(provider, status, description):
    response = httpx.Response(
        status, content=b"body-marker", headers={"X-Private": "header-marker"},
        request=httpx.Request("POST", "https://example.test/private-marker"),
    )
    client = Mock()
    if provider == "openai":
        config = Settings(proxyapi_api_key="key-marker", openai_base_url="https://example.test",
                          standard_model="test-model")
        client.chat.completions.create.side_effect = openai.APIStatusError(
            "exception-marker", response=response, body={"detail": "body-marker"},
        )
        adapter = OpenAIAdapter(config, Mock(return_value=client))
        request = ModelRequest((Message("user", "request-marker"),), Mode.STANDARD)
    else:
        config = Settings(anthropic_api_key="key-marker", anthropic_base_url="https://example.test",
                          thinking_model="test-model")
        client.messages.create.side_effect = anthropic.APIStatusError(
            "exception-marker", response=response, body={"detail": "body-marker"},
        )
        adapter = AnthropicAdapter(config, Mock(return_value=client))
        request = ModelRequest((Message("user", "request-marker"),), Mode.THINKING)

    with pytest.raises(ProviderError) as error:
        adapter.generate(request)
    message = str(error.value)
    assert message == f"HTTP {status}: {description}"
    for marker in ("body-marker", "header-marker", "key-marker", "request-marker",
                   "exception-marker", "private-marker"):
        assert marker not in message
