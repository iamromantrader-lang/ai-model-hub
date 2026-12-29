from collections.abc import Callable

import anthropic

from ai_model_hub.api.openai_adapter import (
    ProviderAuthenticationError, ProviderConfigurationError, ProviderError,
    ProviderModelError, ProviderNetworkError, ProviderPermissionError,
    ProviderRateLimitError, ProviderResponseError, ProviderServerError,
    ProviderTimeoutError,
)
from ai_model_hub.api.status import http_status_message
from ai_model_hub.config import Mode, Settings
from ai_model_hub.core.models import ModelRequest, ModelResponse, TokenUsage


class AnthropicAdapter:
    def __init__(self, settings: Settings, client_factory: Callable[..., object] = anthropic.Anthropic):
        self.settings = settings
        try:
            settings.require_provider(Mode.THINKING)
        except ValueError:
            raise ProviderConfigurationError("Не заполнена конфигурация думающей модели") from None
        if settings.thinking_budget_tokens < 1024 or settings.thinking_budget_tokens >= settings.max_output_tokens:
            raise ProviderConfigurationError("Бюджет размышления должен быть не меньше 1024 и меньше max_tokens")
        self.client = client_factory(
            api_key=settings.anthropic_api_key.get_secret_value(),
            base_url=settings.anthropic_base_url,
            timeout=settings.request_timeout,
            max_retries=0,
        )
        self._closed = False

    def generate(self, request: ModelRequest) -> ModelResponse:
        if self._closed:
            raise ProviderError("Клиент поставщика закрыт")
        if request.mode != Mode.THINKING:
            raise ProviderConfigurationError("Адаптер поддерживает только режим thinking")
        system = []
        messages = []
        for item in request.messages:
            if item.role == "system":
                if messages:
                    raise ProviderConfigurationError("Системный промпт должен предшествовать истории")
                system.append(item.content)
            elif item.role in ("user", "assistant"):
                messages.append({"role": item.role, "content": item.content})
            else:
                raise ProviderConfigurationError("Недопустимая роль сообщения")
        if not messages:
            raise ProviderConfigurationError("Список сообщений пуст")
        params = dict(
            model=self.settings.thinking_model,
            max_tokens=self.settings.max_output_tokens,
            messages=messages,
            thinking={"type": "enabled", "budget_tokens": self.settings.thinking_budget_tokens},
        )
        if system:
            params["system"] = "\n".join(system)
        try:
            response = self.client.messages.create(**params)
        except anthropic.AuthenticationError as error:
            raise ProviderAuthenticationError(http_status_message(error.status_code)) from None
        except anthropic.PermissionDeniedError as error:
            raise ProviderPermissionError(http_status_message(error.status_code)) from None
        except anthropic.NotFoundError as error:
            raise ProviderModelError(http_status_message(error.status_code)) from None
        except anthropic.RateLimitError as error:
            raise ProviderRateLimitError(http_status_message(error.status_code)) from None
        except anthropic.APITimeoutError:
            raise ProviderTimeoutError("Истекло время ожидания") from None
        except anthropic.APIConnectionError:
            raise ProviderNetworkError("Ошибка соединения с поставщиком") from None
        except anthropic.InternalServerError as error:
            raise ProviderServerError(http_status_message(error.status_code)) from None
        except anthropic.APIStatusError as error:
            raise ProviderError(http_status_message(error.status_code)) from None
        try:
            if not isinstance(response.model, str) or not response.model:
                raise TypeError
            text_blocks = []
            thinking_blocks = []
            for block in response.content:
                if block.type == "text":
                    if not isinstance(block.text, str):
                        raise TypeError
                    text_blocks.append(block.text)
                elif block.type == "thinking":
                    if not isinstance(block.thinking, str):
                        raise TypeError
                    thinking_blocks.append(block.thinking)
            usage = None
            if response.usage is not None:
                output_details = getattr(response.usage, "output_tokens_details", None)
                input_tokens = response.usage.input_tokens
                output_tokens = response.usage.output_tokens
                cache_creation_tokens = getattr(response.usage, "cache_creation_input_tokens", None)
                cache_read_tokens = getattr(response.usage, "cache_read_input_tokens", None)
                parts = (input_tokens, output_tokens, cache_creation_tokens, cache_read_tokens)
                total_tokens = None
                if all(type(value) is int and 0 <= value <= 2**63 - 1 for value in parts):
                    total = sum(parts)
                    total_tokens = total if total <= 2**63 - 1 else None
                usage = TokenUsage(
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    reasoning_tokens=None if output_details is None else getattr(output_details, "thinking_tokens", None),
                    total_tokens=total_tokens,
                    cache_creation_tokens=cache_creation_tokens,
                    cache_read_tokens=cache_read_tokens,
                )
            return ModelResponse(
                text="".join(text_blocks), model_id=response.model,
                finish_reason=response.stop_reason,
                reasoning_blocks=tuple(thinking_blocks) if thinking_blocks else None,
                usage=usage,
            )
        except (AttributeError, TypeError, KeyError):
            raise ProviderResponseError("Некорректная структура ответа поставщика") from None

    def close(self) -> None:
        if not self._closed:
            self.client.close()
            self._closed = True

    def __enter__(self) -> "AnthropicAdapter":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
