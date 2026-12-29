from collections.abc import Callable

import openai

from ai_model_hub.api.status import http_status_message
from ai_model_hub.config import Mode, Settings
from ai_model_hub.core.models import ModelRequest, ModelResponse, TokenUsage


class ProviderError(Exception):
    pass


class ProviderConfigurationError(ProviderError):
    pass


class ProviderAuthenticationError(ProviderError):
    pass


class ProviderPermissionError(ProviderError):
    pass


class ProviderModelError(ProviderError):
    pass


class ProviderRateLimitError(ProviderError):
    pass


class ProviderTimeoutError(ProviderError):
    pass


class ProviderNetworkError(ProviderError):
    pass


class ProviderServerError(ProviderError):
    pass


class ProviderResponseError(ProviderError):
    pass


class OpenAIAdapter:
    def __init__(self, settings: Settings, client_factory: Callable[..., object] = openai.OpenAI):
        self.settings = settings
        try:
            settings.require_provider(Mode.STANDARD)
        except ValueError:
            raise ProviderConfigurationError("Не заполнена конфигурация обычной модели") from None
        self.client = client_factory(
            api_key=settings.proxyapi_api_key.get_secret_value(),
            base_url=settings.openai_base_url,
            timeout=settings.request_timeout,
            max_retries=0,
        )
        self._closed = False

    def generate(self, request: ModelRequest) -> ModelResponse:
        if self._closed:
            raise ProviderError("Клиент поставщика закрыт")
        if request.mode not in (Mode.STANDARD, Mode.NORMAL):
            raise ProviderConfigurationError("Адаптер поддерживает только режим standard")
        if not request.messages:
            raise ProviderConfigurationError("Список сообщений пуст")
        try:
            response = self.client.chat.completions.create(
                model=self.settings.standard_model,
                messages=[{"role": item.role, "content": item.content} for item in request.messages],
                max_tokens=self.settings.max_output_tokens,
            )
        except openai.AuthenticationError as error:
            raise ProviderAuthenticationError(http_status_message(error.status_code)) from None
        except openai.PermissionDeniedError as error:
            raise ProviderPermissionError(http_status_message(error.status_code)) from None
        except openai.NotFoundError as error:
            raise ProviderModelError(http_status_message(error.status_code)) from None
        except openai.RateLimitError as error:
            raise ProviderRateLimitError(http_status_message(error.status_code)) from None
        except openai.APITimeoutError:
            raise ProviderTimeoutError("Истекло время ожидания") from None
        except openai.APIConnectionError:
            raise ProviderNetworkError("Ошибка соединения с поставщиком") from None
        except openai.InternalServerError as error:
            raise ProviderServerError(http_status_message(error.status_code)) from None
        except openai.APIStatusError as error:
            raise ProviderError(http_status_message(error.status_code)) from None
        try:
            choice = response.choices[0]
            text = choice.message.content
            if text is not None and not isinstance(text, str):
                raise TypeError
            model_id = response.model
            if not isinstance(model_id, str) or not model_id:
                raise TypeError
            usage = response.usage
            prompt_details = None if usage is None else getattr(usage, "prompt_tokens_details", None)
            completion_details = None if usage is None else getattr(usage, "completion_tokens_details", None)
            tokens = None if usage is None else TokenUsage(
                input_tokens=usage.prompt_tokens,
                output_tokens=usage.completion_tokens,
                total_tokens=usage.total_tokens,
                cache_read_tokens=None if prompt_details is None else getattr(prompt_details, "cached_tokens", None),
                reasoning_tokens=None if completion_details is None else getattr(completion_details, "reasoning_tokens", None),
            )
            return ModelResponse(
                text=text or "", model_id=model_id,
                finish_reason=choice.finish_reason, usage=tokens,
            )
        except (AttributeError, IndexError, TypeError, KeyError):
            raise ProviderResponseError("Некорректная структура ответа поставщика") from None

    def close(self) -> None:
        if not self._closed:
            self.client.close()
            self._closed = True

    def __enter__(self) -> "OpenAIAdapter":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
