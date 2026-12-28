from datetime import datetime, timezone
from decimal import Decimal
from io import StringIO
from unittest.mock import Mock

import pytest
from rich.console import Console

from ai_model_hub.config import Settings
from ai_model_hub.core.models import ModelResponse, TokenUsage
from ai_model_hub.db.connection import Database
from ai_model_hub.db.preferences import PreferencesRepository
from ai_model_hub.db.repository import ConversationRepository
from ai_model_hub.db.usage import UsageRepository
from ai_model_hub.services.conversations import ConversationService
from ai_model_hub.services.costs import CostCalculator, Tariff, TariffCatalog
from ai_model_hub.services.limits import ControlMode, LimitChecker, Limits, SpendingLimitError
from ai_model_hub.ui.stats import show_stats


DATE = datetime(2026, 3, 1, 0, 0, tzinfo=timezone.utc)


def tariff():
    return Tariff("anthropic", "test", "USD", Decimal("1"), Decimal("2"), 1000,
                  "2026-03-01", Decimal("3"), Decimal("0.5"))


def setup(tmp_path, limits=None, response=None, bound=None):
    settings = Settings(sqlite_path=tmp_path / "data.db", thinking_model="test", max_output_tokens=100)
    repo = ConversationRepository(Database(settings.sqlite_path))
    provider = Mock()
    provider.generate.return_value = response or ModelResponse("Ответ", "test", usage=TokenUsage(10, 5))
    service = ConversationService(repo, settings, lambda mode, config: provider,
                                  TariffCatalog((tariff(),)), clock=lambda: DATE,
                                  strict_input_bound=bound)
    if limits:
        service.preferences.set_limits(limits)
    item = service.create("Тест")
    return service, item, provider


def test_disabled_and_estimated_allow(tmp_path):
    service, item, provider = setup(tmp_path)
    service.send(item.id, "Вопрос")
    assert provider.generate.call_count == 1
    service.preferences.set_limits(Limits("USD", daily=Decimal("1"), mode=ControlMode.ESTIMATED))
    service.send(item.id, "Ещё вопрос")
    assert provider.generate.call_count == 2
    assert "не гарантирует" in service.last_limit_warning


def test_estimate_and_reserve():
    price = tariff()
    low = LimitChecker(Limits("USD", per_request=Decimal("0.15"), mode=ControlMode.ESTIMATED,
                              reserve=Decimal("0.10")))
    high = LimitChecker(Limits("USD", per_request=Decimal("0.15"), mode=ControlMode.ESTIMATED,
                               reserve=Decimal("0.50")))
    assert low.check(price, 10, 50, None, None).estimated_cost == Decimal("0.143")
    with pytest.raises(SpendingLimitError):
        high.check(price, 10, 50, None, None)


@pytest.mark.parametrize("limits", [
    Limits("USD", per_request=Decimal("0.01"), mode=ControlMode.ESTIMATED),
    Limits("USD", daily=Decimal(0), mode=ControlMode.ESTIMATED),
    Limits("USD", monthly=Decimal(0), mode=ControlMode.ESTIMATED),
    Limits("USD", daily=Decimal("1"), monthly=Decimal(0), mode=ControlMode.ESTIMATED),
])
def test_blocked_without_network(tmp_path, limits):
    service, item, provider = setup(tmp_path, limits)
    with pytest.raises(SpendingLimitError):
        service.send(item.id, "Вопрос")
    provider.generate.assert_not_called()


def test_missing_tariff_and_unknown_spending(tmp_path):
    service, item, provider = setup(tmp_path, Limits("USD", daily=Decimal(1), mode=ControlMode.ESTIMATED))
    service.tariffs = TariffCatalog()
    with pytest.raises(SpendingLimitError, match="Тариф не настроен"):
        service.send(item.id, "Вопрос")
    service.tariffs = TariffCatalog((tariff(),))
    service.repository.save_exchange(item.id, "old", "Ранее", ModelResponse("Ответ", "test", usage=None), "anthropic", requested_at=DATE.isoformat())
    with pytest.raises(SpendingLimitError, match="остаток неизвестен"):
        service.send(item.id, "Вопрос")
    provider.generate.assert_not_called()


def test_strict_bound(tmp_path):
    limits = Limits("USD", daily=Decimal(1), mode=ControlMode.STRICT)
    service, item, provider = setup(tmp_path, limits)
    with pytest.raises(SpendingLimitError, match="верхней границы"):
        service.send(item.id, "Вопрос")
    provider.generate.assert_not_called()
    service.strict_input_bound = lambda request, provider_name, model_id: 100
    service.send(item.id, "Вопрос")
    assert provider.generate.call_count == 1
    assert service.preferences.limits().mode == ControlMode.STRICT


def test_actual_overrun_blocks_next(tmp_path):
    limits = Limits("USD", daily=Decimal("0.4"), mode=ControlMode.ESTIMATED)
    response = ModelResponse("Ответ", "test", usage=TokenUsage(100, 200))
    service, item, provider = setup(tmp_path, limits, response)
    service.send(item.id, "Вопрос")
    assert "превысили" in service.last_limit_warning
    with pytest.raises(SpendingLimitError):
        service.send(item.id, "Ещё вопрос")
    assert provider.generate.call_count == 1


def test_settings_persist_and_validate(tmp_path):
    db = Database(tmp_path / "data.db")
    preferences = PreferencesRepository(db)
    limits = Limits("USD", Decimal(1), Decimal(5), Decimal("0.5"), ControlMode.ESTIMATED,
                    Decimal("0.45"))
    preferences.set_limits(limits)
    assert PreferencesRepository(Database(tmp_path / "data.db")).limits() == limits
    for value in (Decimal(-1), Decimal("NaN")):
        with pytest.raises(ValueError):
            Limits("USD", daily=value, mode=ControlMode.ESTIMATED)
    with pytest.raises(ValueError):
        Limits("USD", mode=ControlMode.ESTIMATED)


def test_period_currency_and_unknown(tmp_path):
    db = Database(tmp_path / "data.db")
    repo = ConversationRepository(db)
    item = repo.create("Тест")
    response = ModelResponse("Ответ", "test", usage=TokenUsage(2, 3))
    repo.save_exchange(item.id, "a", "Вопрос", response, "anthropic",
                       CostCalculator.calculate(response.usage, tariff()))
    with db.connect() as connection:
        connection.execute("UPDATE token_usage SET requested_at = ?", ("2026-02-28T23:59:59+00:00",))
    usage = UsageRepository(db)
    assert usage.spent("USD", "2026-03-01", "2026-04-01") == Decimal(0)
    assert usage.spent("USD", "2026-02-01", "2026-03-01") is not None
    assert usage.spent("EUR", "2026-02-01", "2026-03-01") is None
    repo.save_exchange(item.id, "b", "Ещё", ModelResponse("Ответ", "test", usage=None), "anthropic")
    with db.connect() as connection:
        connection.execute("UPDATE token_usage SET requested_at = ? WHERE estimated_cost IS NULL",
                           ("2026-03-01T00:00:00+00:00",))
    assert usage.spent("USD", "2026-03-01", "2026-04-01") is None


def test_cache_reasoning_and_stats(tmp_path):
    price = tariff()
    usage = TokenUsage(100, 50, reasoning_tokens=40, cache_creation_tokens=20, cache_read_tokens=30)
    cost = CostCalculator.calculate(usage, price)
    assert cost.amount == (Decimal(100) * price.input_price + Decimal(50) * price.output_price +
                           Decimal(20) * price.cache_creation_price + Decimal(30) * price.cache_read_price) / 1000
    service, item, _ = setup(tmp_path, Limits("USD", daily=Decimal(1), mode=ControlMode.ESTIMATED))
    service.send(item.id, "Вопрос")
    stream = StringIO()
    show_stats(Console(file=stream, width=100, force_terminal=False, color_system=None),
               service.repository.database, item.id, DATE)
    output = stream.getvalue()
    assert "Сегодня" in output and "Этот месяц" in output
    assert "Остаток" in output and "оценка" in output
