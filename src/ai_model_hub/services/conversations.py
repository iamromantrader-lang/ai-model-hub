from uuid import uuid4
import sqlite3
import logging
from datetime import datetime, timedelta, timezone

from ai_model_hub.config import Mode, Settings
from ai_model_hub.core.models import Message, ModelResponse
from ai_model_hub.core.provider import AIProvider
from ai_model_hub.db.repository import Conversation, ConversationRepository
from ai_model_hub.db.preferences import PreferencesRepository
from ai_model_hub.db.usage import UsageRepository
from ai_model_hub.prompts.catalog import get_specialization
from ai_model_hub.services.costs import CostCalculator, TariffCatalog
from ai_model_hub.services.limits import LimitChecker, SpendingLimitError
from ai_model_hub.services.context import ContextBuilder
from ai_model_hub.services.provider_selection import select_provider

LOG = logging.getLogger(__name__)


class PostResponsePersistenceError(RuntimeError):
    def __init__(self, response: ModelResponse):
        super().__init__("Ответ получен, но не сохранён. Поставщик мог списать средства")
        self.response = response


class ConversationService:
    def __init__(self, repository: ConversationRepository, settings: Settings,
                 provider_factory=select_provider, tariff_catalog: TariffCatalog | None = None,
                 clock=None, strict_input_bound=None):
        self.repository = repository
        self.settings = settings
        self.provider_factory = provider_factory
        self.context = ContextBuilder(settings.context_max_messages, settings.context_max_chars,
                                      settings.context_max_input_tokens)
        self.tariffs = tariff_catalog or TariffCatalog.from_file(settings.tariff_file)
        self.preferences = PreferencesRepository(repository.database)
        self.usage = UsageRepository(repository.database)
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self.strict_input_bound = strict_input_bound
        self.last_limit_warning: str | None = None
        self.unrecorded_response = False

    def create(self, title: str, system_prompt: str = "", mode: Mode = Mode.THINKING,
               specialization_id: str = "general") -> Conversation:
        specialization = get_specialization(specialization_id)
        return self.repository.create(title, mode, system_prompt or specialization.prompt,
                                      specialization_id)

    def change_specialization(self, identifier: str, specialization_id: str) -> Conversation:
        specialization = get_specialization(specialization_id)
        return self.repository.update(identifier, specialization_id=specialization_id,
                                      system_prompt=specialization.prompt)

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
        if self.unrecorded_response:
            raise SpendingLimitError("Предыдущий ответ не сохранён. Новые запросы заблокированы до перезапуска")
        request_id = request_id or str(uuid4())
        if self.repository.saved_response(request_id, identifier):
            return None
        conversation = self.repository.get(identifier)
        request = self.context.build(conversation, self.repository.history(identifier), user_text)
        provider_name = "anthropic" if conversation.mode == Mode.THINKING else "openai"
        configured_model = self.settings.thinking_model if conversation.mode == Mode.THINKING else self.settings.standard_model
        tariff = self.tariffs.get(provider_name, configured_model)
        limits = self.preferences.limits()
        self.last_limit_warning = None
        if limits and limits.active:
            moment = self.clock().astimezone(timezone.utc)
            day = moment.replace(hour=0, minute=0, second=0, microsecond=0)
            month = day.replace(day=1)
            next_month = (month.replace(year=month.year + 1, month=1) if month.month == 12
                          else month.replace(month=month.month + 1))
            spent_day = self.usage.spent(limits.currency, day.isoformat(),
                                         (day + timedelta(days=1)).isoformat()) if limits.daily is not None else None
            spent_month = self.usage.spent(limits.currency, month.isoformat(),
                                           next_month.isoformat()) if limits.monthly is not None else None
            if limits.mode.value == "strict":
                input_count = self.strict_input_bound(request, provider_name, configured_model) if self.strict_input_bound else None
                verified = type(input_count) is int and input_count >= 0
            else:
                input_count = self.context.estimate_chars(sum(len(item.content) for item in request.messages))
                input_count += 4 * len(request.messages)
                verified = False
            decision = LimitChecker(limits).check(tariff, input_count, self.settings.max_output_tokens,
                                                  spent_day, spent_month, verified_upper_bound=verified)
            self.last_limit_warning = decision.warning
        provider: AIProvider = self.provider_factory(conversation.mode, self.settings)
        try:
            response = provider.generate(request)
        finally:
            try:
                provider.close()
            except Exception as error:
                LOG.warning("Не удалось закрыть клиент поставщика: %s", type(error).__name__)
        cost = CostCalculator.calculate(response.usage, self.tariffs.get(provider_name, response.model_id))
        try:
            self.repository.save_exchange(identifier, request_id, user_text, response, provider_name, cost,
                                          self.clock().astimezone(timezone.utc).isoformat())
        except (sqlite3.Error, OverflowError, TypeError, ValueError):
            self.unrecorded_response = True
            raise PostResponsePersistenceError(response) from None
        try:
            if limits and limits.active and cost.amount is not None and cost.currency == limits.currency:
                moment = self.clock().astimezone(timezone.utc)
                day = moment.replace(hour=0, minute=0, second=0, microsecond=0)
                month = day.replace(day=1)
                next_month = (month.replace(year=month.year + 1, month=1) if month.month == 12
                              else month.replace(month=month.month + 1))
                day_total = self.usage.spent(limits.currency, day.isoformat(),
                                             (day + timedelta(days=1)).isoformat()) if limits.daily is not None else None
                month_total = self.usage.spent(limits.currency, month.isoformat(),
                                               next_month.isoformat()) if limits.monthly is not None else None
                if ((limits.per_request is not None and cost.amount > limits.per_request) or
                        (limits.daily is not None and day_total is not None and day_total > limits.daily) or
                        (limits.monthly is not None and month_total is not None and month_total > limits.monthly)):
                    self.last_limit_warning = "Расчётные расходы превысили локальный лимит"
        except sqlite3.Error as error:
            LOG.error("Не удалось проверить остаток после сохранения ответа: %s", type(error).__name__)
            self.last_limit_warning = "Ответ сохранён, но остаток бюджета недоступен"
        if limits and limits.active and cost.currency != limits.currency:
            self.last_limit_warning = "Фактическую стоимость нельзя сравнить с лимитом из-за валюты или отсутствующего тарифа"
        return response
