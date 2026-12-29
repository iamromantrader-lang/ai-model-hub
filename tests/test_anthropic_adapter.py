from decimal import Decimal
from types import SimpleNamespace as NS
from unittest.mock import Mock

import anthropic
import httpx
import pytest

from ai_model_hub.api.anthropic_adapter import AnthropicAdapter
from ai_model_hub.api.openai_adapter import (
    ProviderAuthenticationError, ProviderConfigurationError, ProviderModelError,
    ProviderNetworkError, ProviderPermissionError, ProviderRateLimitError,
    ProviderResponseError, ProviderServerError, ProviderTimeoutError,
)
from ai_model_hub.config import Mode, Settings
from ai_model_hub.core.models import Message, ModelRequest
from ai_model_hub.main import main
from ai_model_hub.services.costs import CostCalculator, Tariff
from ai_model_hub.services.provider_selection import parse_mode, select_provider


def settings(**overrides):
    return Settings.model_validate({
        "anthropic_api_key": "private-marker", "anthropic_base_url": "https://example.test",
        "thinking_model": "test-model", "max_output_tokens": 2048,
        "thinking_budget_tokens": 1024, **overrides,
    })


def result(blocks=None, usage=None, reason="end_turn"):
    return NS(model="test-model", content=blocks if blocks is not None else [],
              usage=usage, stop_reason=reason)


def adapter(response=None):
    client = Mock()
    client.messages.create.return_value = response if response is not None else result()
    factory = Mock(return_value=client)
    return AnthropicAdapter(settings(), factory), client, factory


def request():
    return ModelRequest((Message("system", "Правило"), Message("user", "Ранее"),
                         Message("assistant", "Ответ"), Message("user", "Вопрос")))


def test_request():
    instance, client, factory = adapter()
    original = request()
    instance.generate(original)
    sent = client.messages.create.call_args.kwargs
    assert sent["system"] == "Правило"
    assert sent["messages"] == [{"role": "user", "content": "Ранее"},
                                 {"role": "assistant", "content": "Ответ"},
                                 {"role": "user", "content": "Вопрос"}]
    assert original.messages[0].role == "system"
    assert sent["thinking"] == {"type": "enabled", "budget_tokens": 1024}
    assert sent["max_tokens"] == 2048
    assert "temperature" not in sent
    assert factory.call_args.kwargs["max_retries"] == 0


def test_default_token_limits_allow_thinking():
    config = Settings(anthropic_api_key="private-marker", anthropic_base_url="https://example.test",
                      thinking_model="test-model")
    instance = AnthropicAdapter(config, Mock(return_value=Mock()))
    assert config.thinking_budget_tokens >= 1024
    assert config.thinking_budget_tokens < config.max_output_tokens
    instance.close()


@pytest.mark.parametrize("config", [
    Settings(), settings(thinking_budget_tokens=1023), settings(thinking_budget_tokens=2048),
])
def test_configuration(config):
    with pytest.raises(ProviderConfigurationError) as error:
        AnthropicAdapter(config, Mock())
    assert "private-marker" not in str(error.value)


def test_blocks_and_usage():
    blocks = [NS(type="thinking", thinking="Мысль", signature="secret-signature"),
              NS(type="text", text="Привет"), NS(type="redacted_thinking", data="hidden"),
              NS(type="unknown"), NS(type="text", text=" мир")]
    usage = NS(input_tokens=2, output_tokens=4, cache_creation_input_tokens=1,
               cache_read_input_tokens=3)
    instance, _, _ = adapter(result(blocks, usage, "max_tokens"))
    response = instance.generate(request())
    assert response.text == "Привет мир"
    assert response.reasoning_blocks == ("Мысль",)
    assert response.finish_reason == "max_tokens"
    assert (response.usage.input_tokens, response.usage.output_tokens,
            response.usage.cache_creation_tokens, response.usage.cache_read_tokens) == (2, 4, 1, 3)
    assert response.usage.total_tokens == 10
    assert "secret-signature" not in repr(response)


def test_optional_thinking_token_usage():
    usage = NS(input_tokens=2, output_tokens=7,
               output_tokens_details=NS(thinking_tokens=3))
    instance, _, _ = adapter(result(usage=usage))
    tokens = instance.generate(request()).usage
    assert tokens.reasoning_tokens == 3
    assert tokens.output_tokens == 7
    assert tokens.total_tokens is None
    assert CostCalculator.calculate(tokens, Tariff("anthropic", "test-model", "USD",
                                     Decimal("1"), Decimal("1"), 1, "2026-01-01")).amount == 9


@pytest.mark.parametrize("incoming, outgoing, created, read, thinking, expected", [
    (92, 17, 0, 0, 5, 109),
    (92, 17, 4, 3, 5, 116),
    (None, 17, 0, 0, 5, None),
    (92, None, 0, 0, 5, None),
    (92, 17, None, 0, 5, None),
    (92, 17, 0, None, 5, None),
])
def test_total_tokens_include_cache_once_without_recounting_thinking(
        incoming, outgoing, created, read, thinking, expected):
    usage = NS(input_tokens=incoming, output_tokens=outgoing,
               cache_creation_input_tokens=created, cache_read_input_tokens=read,
               output_tokens_details=NS(thinking_tokens=thinking))
    instance, _, _ = adapter(result(usage=usage))
    assert instance.generate(request()).usage.total_tokens == expected


def test_empty_and_missing_usage():
    instance, _, _ = adapter()
    response = instance.generate(request())
    assert response.text == "" and response.reasoning_blocks is None and response.usage is None


def test_malformed():
    instance, _, _ = adapter(NS(model=None, content=[], usage=None, stop_reason=None))
    with pytest.raises(ProviderResponseError):
        instance.generate(request())


@pytest.mark.parametrize("sdk_error, status, expected", [
    (anthropic.AuthenticationError, 401, ProviderAuthenticationError),
    (anthropic.PermissionDeniedError, 403, ProviderPermissionError),
    (anthropic.NotFoundError, 404, ProviderModelError),
    (anthropic.RateLimitError, 429, ProviderRateLimitError),
    (anthropic.InternalServerError, 500, ProviderServerError),
])
def test_status_errors(sdk_error, status, expected):
    instance, client, _ = adapter()
    response = httpx.Response(status, request=httpx.Request("POST", "https://example.test"))
    client.messages.create.side_effect = sdk_error("private-marker", response=response, body=None)
    with pytest.raises(expected) as error:
        instance.generate(request())
    assert f"HTTP {status}:" in str(error.value)
    assert "private-marker" not in str(error.value)


@pytest.mark.parametrize("sdk_error, expected", [
    (anthropic.APITimeoutError, ProviderTimeoutError),
    (anthropic.APIConnectionError, ProviderNetworkError),
])
def test_network_errors(sdk_error, expected):
    instance, client, _ = adapter()
    client.messages.create.side_effect = sdk_error(request=httpx.Request("POST", "https://example.test"))
    with pytest.raises(expected):
        instance.generate(request())


def test_close():
    instance, client, _ = adapter()
    with instance:
        instance.generate(request())
    instance.close()
    client.close.assert_called_once()


def test_mode_selection(monkeypatch, capsys, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert parse_mode("") == Mode.THINKING
    assert parse_mode("normal") == Mode.NORMAL
    with pytest.raises(ValueError):
        parse_mode("unknown")
    for value in ("", "normal"):
        choices = iter((value, "8"))
        monkeypatch.setattr("builtins.input", lambda _, items=choices: next(items))
        assert main() == 0
    choices = iter(("wrong", "", "8"))
    monkeypatch.setattr("builtins.input", lambda _, items=choices: next(items))
    assert main() == 0
    assert "private-marker" not in capsys.readouterr().out


def test_only_selected_provider(monkeypatch):
    calls = []
    monkeypatch.setattr("ai_model_hub.services.provider_selection.AnthropicAdapter",
                        lambda _: calls.append("thinking") or Mock())
    monkeypatch.setattr("ai_model_hub.services.provider_selection.OpenAIAdapter",
                        lambda _: calls.append("normal") or Mock())
    select_provider(Mode.THINKING, settings())
    assert calls == ["thinking"]
    select_provider(Mode.NORMAL, settings())
    assert calls == ["thinking", "normal"]
