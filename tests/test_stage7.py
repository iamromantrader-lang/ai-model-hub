import sqlite3
from decimal import Decimal
from pathlib import Path
from unittest.mock import Mock

import pytest

from ai_model_hub.config import Mode, Settings
from ai_model_hub.core.models import ModelResponse, TokenUsage
from ai_model_hub.db.connection import Database
from ai_model_hub.db.preferences import PreferencesRepository
from ai_model_hub.db.repository import ConversationRepository
from ai_model_hub.prompts.catalog import CATALOG
from ai_model_hub.services.context import ContextTooLargeError
from ai_model_hub.services.conversations import ConversationService
from ai_model_hub.services.costs import CostCalculator, Tariff, TariffCatalog
from ai_model_hub.services.limits import ControlMode, Limits, SpendingLimitError


def tariff(provider="anthropic", model="test"):
    return Tariff(provider, model, "USD", Decimal("3"), Decimal("15"), 1000000,
                  "2026-01-01", Decimal("3.75"), Decimal("0.3"))


def test_catalog_and_role(tmp_path):
    assert len(CATALOG) == 6
    assert len({item.id for item in CATALOG}) == 6
    settings = Settings(sqlite_path=tmp_path / "test.db")
    repository = ConversationRepository(Database(settings.sqlite_path))
    provider = Mock()
    provider.generate.return_value = ModelResponse("Ответ", "test")
    service = ConversationService(repository, settings, lambda mode, config: provider)
    item = service.create("Тест")
    assert item.specialization_id == "general"
    service.send(item.id, "Вопрос")
    changed = service.change_specialization(item.id, "developer")
    assert changed.mode == Mode.THINKING
    assert changed.specialization_id == "developer"
    assert len(service.history(item.id)) == 2
    assert ConversationRepository(Database(settings.sqlite_path)).get(item.id).specialization_id == "developer"


def test_v1_migration(tmp_path):
    from ai_model_hub.db.schema import SCHEMA
    path = tmp_path / "old.db"
    with sqlite3.connect(path) as connection:
        for statement in SCHEMA.split(";"):
            if statement.strip():
                connection.execute(statement)
        connection.execute("PRAGMA user_version = 1")
        connection.execute("INSERT INTO conversations VALUES ('old', 'Старый', 'thinking', 'Свой текст', '2026', '2026', 0)")
    database = Database(path)
    item = ConversationRepository(database).get("old")
    assert item.system_prompt == "Свой текст"
    assert item.specialization_id is None
    assert Database(path).path == path
    with database.connect() as connection:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == 2


def test_context_approximation(tmp_path):
    settings = Settings(sqlite_path=tmp_path / "test.db", context_max_input_tokens=2)
    service = ConversationService(ConversationRepository(Database(settings.sqlite_path)), settings, lambda *args: Mock())
    item = service.create("Тест", "Коротко")
    with pytest.raises(ContextTooLargeError):
        service.context.build(item, (), "Очень длинный запрос")
    assert service.context.estimate_chars(5) == 2


def test_decimal_cost_and_missing():
    price = tariff()
    usage = TokenUsage(100, 50, reasoning_tokens=10, cache_creation_tokens=20, cache_read_tokens=30)
    cost = CostCalculator.calculate(usage, price)
    assert cost.amount == (Decimal(100) * Decimal(3) + Decimal(50) * Decimal(15) +
                           Decimal(20) * Decimal("3.75") + Decimal(30) * Decimal("0.3")) / Decimal(1000000)
    assert CostCalculator.calculate(usage, None).amount is None
    assert CostCalculator.calculate(TokenUsage(), price).amount is None


def test_historical_cost_and_limits(tmp_path):
    settings = Settings(sqlite_path=tmp_path / "test.db")
    repository = ConversationRepository(Database(settings.sqlite_path))
    provider = Mock()
    provider.generate.return_value = ModelResponse("Ответ", "test", usage=TokenUsage(100, 50))
    service = ConversationService(repository, settings, lambda mode, config: provider,
                                  TariffCatalog((tariff(),)))
    item = service.create("Тест")
    service.send(item.id, "Вопрос")
    with repository.database.connect() as connection:
        row = connection.execute("SELECT estimated_cost, cost_currency, tariff_snapshot FROM token_usage").fetchone()
    assert Decimal(row[0]) > 0 and row[1] == "USD" and "2026-01-01" in row[2]
    PreferencesRepository(repository.database).set_limits(Limits("USD", daily=Decimal("0.00001"), mode=ControlMode.ESTIMATED))
    with pytest.raises(SpendingLimitError):
        service.send(item.id, "Ещё вопрос")
    assert provider.generate.call_count == 1
