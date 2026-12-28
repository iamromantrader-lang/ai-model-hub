from types import SimpleNamespace as NS
from unittest.mock import Mock

import httpx
import openai
import pytest

from ai_model_hub.api.openai_adapter import (
    OpenAIAdapter, ProviderAuthenticationError, ProviderConfigurationError,
    ProviderModelError, ProviderNetworkError, ProviderPermissionError,
    ProviderRateLimitError, ProviderResponseError, ProviderServerError,
    ProviderTimeoutError,
)
from ai_model_hub.config import Mode, Settings
from ai_model_hub.core.models import Message, ModelRequest, ModelResponse
from ai_model_hub.services.chat import ChatService


def settings(**overrides):
    return Settings.model_validate({
        "proxyapi_api_key": "secret-marker", "openai_base_url": "https://example.test/v1",
        "standard_model": "test-model", **overrides,
    })


def answer(text="Ответ", usage=None, reason="stop"):
    return NS(choices=[NS(message=NS(content=text), finish_reason=reason)],
              model="test-model", usage=usage)


def adapter(response=None, config=None):
    client = Mock()
    client.chat.completions.create.return_value = response or answer()
    factory = Mock(return_value=client)
    instance = OpenAIAdapter(config or settings(), factory)
    return instance, client, factory


def request():
    return ModelRequest((Message("system", "Правило"), Message("user", "Ранее"),
                         Message("assistant", "Ответ"), Message("user", "Вопрос")), Mode.STANDARD)


def test_request_messages_and_settings():
    instance, client, factory = adapter(config=settings(max_output_tokens=77, request_timeout=12))
    instance.generate(request())
    kwargs = client.chat.completions.create.call_args.kwargs
    assert kwargs["model"] == "test-model"
    assert kwargs["max_tokens"] == 77
    assert kwargs["messages"] == [
        {"role": "system", "content": "Правило"}, {"role": "user", "content": "Ранее"},
        {"role": "assistant", "content": "Ответ"}, {"role": "user", "content": "Вопрос"},
    ]
    assert factory.call_args.kwargs["timeout"] == 12
    assert factory.call_args.kwargs["base_url"] == "https://example.test/v1"
    assert factory.call_args.kwargs["max_retries"] == 0


@pytest.mark.parametrize("response, text, reason, usage", [
    (answer(), "Ответ", "stop", None),
    (answer(None, None, "length"), "", "length", None),
    (answer("Текст", NS(prompt_tokens=5, completion_tokens=7, total_tokens=12)), "Текст", "stop", (5, 7, 12)),
])
def test_normalization(response, text, reason, usage):
    instance, _, _ = adapter(response)
    result = instance.generate(request())
    assert (result.text, result.model_id, result.finish_reason) == (text, "test-model", reason)
    assert result.reasoning_blocks is None
    assert (None if result.usage is None else
            (result.usage.input_tokens, result.usage.output_tokens, result.usage.total_tokens)) == usage


@pytest.mark.parametrize("details, expected", [
    (NS(cached_tokens=3), 3),
    (NS(cached_tokens=0), 0),
    (None, None),
])
def test_cached_prompt_tokens(details, expected):
    usage = NS(prompt_tokens=5, completion_tokens=7, total_tokens=12,
               prompt_tokens_details=details)
    instance, _, _ = adapter(answer(usage=usage))
    assert instance.generate(request()).usage.cache_read_tokens == expected


@pytest.mark.parametrize("bad", [NS(choices=[], model="test-model", usage=None),
                                  answer(text=["не текст"]), NS(choices=[NS(message=NS(content="x"), finish_reason="stop")], model=None, usage=None)])
def test_bad_response(bad):
    instance, _, _ = adapter(bad)
    with pytest.raises(ProviderResponseError):
        instance.generate(request())


def test_configuration_and_secret():
    with pytest.raises(ProviderConfigurationError) as error:
        OpenAIAdapter(Settings(), Mock())
    assert "secret-marker" not in str(error.value)
    instance, _, _ = adapter()
    with pytest.raises(ProviderConfigurationError):
        instance.generate(ModelRequest((Message("user", "x"),), Mode.THINKING))


@pytest.mark.parametrize("sdk_error, status, expected", [
    (openai.AuthenticationError, 401, ProviderAuthenticationError),
    (openai.PermissionDeniedError, 403, ProviderPermissionError),
    (openai.NotFoundError, 404, ProviderModelError),
    (openai.RateLimitError, 429, ProviderRateLimitError),
    (openai.InternalServerError, 500, ProviderServerError),
])
def test_status_errors(sdk_error, status, expected):
    response = httpx.Response(status, request=httpx.Request("POST", "https://example.test/v1"))
    instance, client, _ = adapter()
    client.chat.completions.create.side_effect = sdk_error("secret-marker", response=response, body=None)
    with pytest.raises(expected) as error:
        instance.generate(request())
    assert f"HTTP {status}:" in str(error.value)
    assert "secret-marker" not in str(error.value)


@pytest.mark.parametrize("sdk_error, expected", [
    (openai.APITimeoutError, ProviderTimeoutError),
    (openai.APIConnectionError, ProviderNetworkError),
])
def test_connection_errors(sdk_error, expected):
    instance, client, _ = adapter()
    client.chat.completions.create.side_effect = sdk_error(request=httpx.Request("POST", "https://example.test/v1"))
    with pytest.raises(expected):
        instance.generate(request())


def test_close():
    instance, client, _ = adapter()
    with instance:
        instance.generate(request())
    instance.close()
    client.close.assert_called_once()
    with pytest.raises(Exception, match="закрыт"):
        instance.generate(request())


def test_service_injection():
    provider = Mock()
    provider.generate.return_value = ModelResponse("Готово", "test-model")
    result = ChatService(provider).reply("Вопрос", system_prompt="Правило",
                                         history=(Message("assistant", "Ранее"),), mode=Mode.STANDARD)
    assert result.text == "Готово"
    sent = provider.generate.call_args.args[0]
    assert [item.role for item in sent.messages] == ["system", "assistant", "user"]
    assert sent.mode is Mode.STANDARD
