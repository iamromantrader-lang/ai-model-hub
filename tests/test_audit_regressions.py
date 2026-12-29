import sqlite3
from io import StringIO
from pathlib import Path

import pytest
from rich.console import Console

from ai_model_hub.core.models import ModelResponse, TokenUsage
from ai_model_hub.db.connection import Database
from ai_model_hub.db.repository import ConversationRepository
from ai_model_hub.db.schema import SCHEMA
from ai_model_hub.ui.stats import show_stats


def test_failed_migration_rolls_back(tmp_path, monkeypatch):
    path = tmp_path / "old.db"
    with sqlite3.connect(path) as connection:
        for statement in SCHEMA.split(";"):
            if statement.strip():
                connection.execute(statement)
        connection.execute("PRAGMA user_version = 1")
        connection.execute("INSERT INTO conversations VALUES ('old', 'Тест', 'thinking', 'Свой текст', '2026', '2026', 0)")
    monkeypatch.setattr("ai_model_hub.db.connection.MIGRATION_2", (
        "ALTER TABLE conversations ADD COLUMN specialization_id TEXT", "INVALID STATEMENT",
    ))
    with pytest.raises(sqlite3.Error):
        Database(path)
    with sqlite3.connect(path) as connection:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == 1
        columns = [row[1] for row in connection.execute("PRAGMA table_info(conversations)")]
        assert "specialization_id" not in columns
        assert connection.execute("SELECT system_prompt FROM conversations WHERE id = 'old'").fetchone()[0] == "Свой текст"


def test_untrusted_model_id_in_stats(tmp_path):
    database = Database(tmp_path / "data.db")
    repository = ConversationRepository(database)
    conversation = repository.create("Тест")
    repository.save_exchange(conversation.id, "r", "Вопрос",
                             ModelResponse("Ответ", "[bold]\x1b]0;title\x07", usage=TokenUsage(1, 2)), "openai")
    stream = StringIO()
    console = Console(file=stream, width=80, force_terminal=False, color_system=None)
    show_stats(console, database, conversation.id)
    output = stream.getvalue()
    assert "\x1b" not in output and "\x07" not in output
    assert "[bold]" in output and "\\u001b" in output


def test_paid_response_write_failure_blocks_retry(tmp_path):
    from unittest.mock import Mock
    from ai_model_hub.config import Settings
    from ai_model_hub.services.conversations import ConversationService, PostResponsePersistenceError
    from ai_model_hub.services.limits import SpendingLimitError

    settings = Settings(sqlite_path=tmp_path / "data.db")
    repository = ConversationRepository(Database(settings.sqlite_path))
    provider = Mock()
    provider.generate.return_value = ModelResponse("Ответ", "тест")
    service = ConversationService(repository, settings, lambda *args: provider)
    item = service.create("Тест")
    repository.save_exchange = Mock(side_effect=sqlite3.OperationalError("нет доступа"))
    with pytest.raises(PostResponsePersistenceError) as error:
        service.send(item.id, "Вопрос", "r")
    assert error.value.response.text == "Ответ"
    with pytest.raises(SpendingLimitError, match="заблокированы"):
        service.send(item.id, "Вопрос", "r")
    assert provider.generate.call_count == 1
    assert service.history(item.id) == ()


def test_legacy_and_corrupt_limits_block_until_replaced(tmp_path):
    from ai_model_hub.db.preferences import PreferencesRepository
    from ai_model_hub.services.limits import ControlMode, Limits, SpendingLimitError

    preferences = PreferencesRepository(Database(tmp_path / "data.db"))
    for value in ('{"currency":"USD","daily":"0"}', '{}',
                  '{"currency":"USD","daily":"bad","mode":"estimated"}'):
        preferences.set("limits", value)
        with pytest.raises(SpendingLimitError):
            preferences.limits()
    preferences.set_limits(Limits("USD", daily=__import__('decimal').Decimal(1), mode=ControlMode.ESTIMATED))
    assert preferences.limits().mode == ControlMode.ESTIMATED


@pytest.mark.parametrize("invalid_bound", [False, 0.1])
def test_strict_rejects_non_integer_bound(tmp_path, invalid_bound):
    from decimal import Decimal
    from unittest.mock import Mock
    from ai_model_hub.config import Settings
    from ai_model_hub.services.conversations import ConversationService
    from ai_model_hub.services.costs import Tariff, TariffCatalog
    from ai_model_hub.services.limits import ControlMode, Limits, SpendingLimitError

    settings = Settings(sqlite_path=tmp_path / "data.db", thinking_model="test", max_output_tokens=10)
    provider = Mock()
    repository = ConversationRepository(Database(settings.sqlite_path))
    tariff = Tariff("anthropic", "test", "USD", Decimal(1), Decimal(1), 1000, "2026-03-01")
    service = ConversationService(repository, settings, lambda *args: provider,
                                  TariffCatalog((tariff,)), strict_input_bound=lambda *args: invalid_bound)
    service.preferences.set_limits(Limits("USD", daily=Decimal(1), mode=ControlMode.STRICT))
    item = service.create("Тест")
    with pytest.raises(SpendingLimitError):
        service.send(item.id, "Вопрос")
    provider.generate.assert_not_called()


def test_negative_stored_cost_is_unknown(tmp_path):
    from ai_model_hub.db.usage import UsageRepository
    database = Database(tmp_path / "data.db")
    repository = ConversationRepository(database)
    item = repository.create("Тест")
    repository.save_exchange(item.id, "r", "Вопрос", ModelResponse("Ответ", "тест", usage=TokenUsage(1, 2)),
                             "openai")
    with database.connect() as connection:
        connection.execute("UPDATE token_usage SET estimated_cost = '-100', cost_currency = 'USD'")
    assert UsageRepository(database).spent("USD", "2000", "3000") is None


def test_stats_read_error_does_not_claim_failed_save(tmp_path, monkeypatch):
    from io import StringIO
    from unittest.mock import Mock
    from rich.console import Console
    from ai_model_hub.config import Settings
    from ai_model_hub.services.conversations import ConversationService
    from ai_model_hub.ui.dialog import run_dialog
    from ai_model_hub.ui.input import InputReader

    settings = Settings(sqlite_path=tmp_path / "data.db")
    repository = ConversationRepository(Database(settings.sqlite_path))
    provider = Mock()
    provider.generate.return_value = ModelResponse("Ответ", "тест")
    service = ConversationService(repository, settings, lambda *args: provider)
    item = service.create("Тест")
    monkeypatch.setattr("ai_model_hub.ui.dialog.show_stats",
                        lambda *args: (_ for _ in ()).throw(sqlite3.OperationalError("нет доступа")))
    stream = StringIO()
    console = Console(file=stream, width=80, force_terminal=False, color_system=None)
    choices = iter(("Вопрос", "/menu"))
    run_dialog(console, InputReader(lambda _: next(choices)), service, item.id)
    assert len(service.history(item.id)) == 2
    assert "Ответ сохранён, но статистика недоступна" in stream.getvalue()
    assert "не сохранён" not in stream.getvalue()


def test_close_failure_does_not_repeat_paid_response(tmp_path):
    from unittest.mock import Mock
    from ai_model_hub.config import Settings
    from ai_model_hub.services.conversations import ConversationService

    settings = Settings(sqlite_path=tmp_path / "data.db")
    repository = ConversationRepository(Database(settings.sqlite_path))
    provider = Mock()
    provider.generate.return_value = ModelResponse("Ответ", "тест")
    provider.close.side_effect = OSError("ошибка закрытия")
    service = ConversationService(repository, settings, lambda *args: provider)
    item = service.create("Тест")
    assert service.send(item.id, "Вопрос", "r").text == "Ответ"
    assert service.send(item.id, "Вопрос", "r") is None
    assert provider.generate.call_count == 1
    assert len(service.history(item.id)) == 2


def test_post_save_statistics_error_keeps_saved_response(tmp_path):
    from decimal import Decimal
    from unittest.mock import Mock
    from ai_model_hub.config import Settings
    from ai_model_hub.services.conversations import ConversationService
    from ai_model_hub.services.costs import Tariff, TariffCatalog
    from ai_model_hub.services.limits import ControlMode, Limits

    settings = Settings(sqlite_path=tmp_path / "data.db", thinking_model="test", max_output_tokens=10)
    repository = ConversationRepository(Database(settings.sqlite_path))
    provider = Mock()
    provider.generate.return_value = ModelResponse("Ответ", "test", usage=TokenUsage(1, 2))
    tariff = Tariff("anthropic", "test", "USD", Decimal(1), Decimal(1), 1000, "2026-03-01")
    service = ConversationService(repository, settings, lambda *args: provider, TariffCatalog((tariff,)))
    service.preferences.set_limits(Limits("USD", daily=Decimal(1), mode=ControlMode.ESTIMATED))
    original_spent = service.usage.spent
    calls = 0
    def fail_after_save(*args):
        nonlocal calls
        calls += 1
        if calls > 1:
            raise sqlite3.OperationalError("нет доступа")
        return original_spent(*args)
    service.usage.spent = fail_after_save
    item = service.create("Тест")
    assert service.send(item.id, "Вопрос").text == "Ответ"
    assert "Ответ сохранён" in service.last_limit_warning
    assert len(service.history(item.id)) == 2


def test_invalid_token_count_saved_as_unknown(tmp_path):
    database = Database(tmp_path / "data.db")
    repository = ConversationRepository(database)
    item = repository.create("Тест")
    repository.save_exchange(item.id, "r", "Вопрос", ModelResponse("Ответ", "тест",
                             usage=TokenUsage(2**64, 1)), "openai")
    with database.connect() as connection:
        row = connection.execute("SELECT input_tokens FROM token_usage").fetchone()
    assert row[0] is None


def test_malicious_currency_and_stats_values(tmp_path):
    from decimal import Decimal
    from ai_model_hub.services.costs import Tariff
    from ai_model_hub.ui.output import show_response

    with pytest.raises(ValueError):
        Tariff("openai", "test", "[bold]", Decimal(1), Decimal(1), 1000, "2026-03-01")
    stream = StringIO()
    console = Console(file=stream, width=80, force_terminal=False, color_system=None)
    show_response(console, ModelResponse("Ответ", "тест", usage=TokenUsage("[bold]\x1b[31m", 2)))
    assert "\x1b" not in stream.getvalue()
    assert "Входящие: нет данных" in stream.getvalue()


def test_oversized_usage_cost_is_unknown():
    from decimal import Decimal
    from ai_model_hub.services.costs import CostCalculator, Tariff
    tariff = Tariff("openai", "test", "USD", Decimal(1), Decimal(1), 1000, "2026-03-01")
    assert CostCalculator.calculate(TokenUsage(2**64, 1), tariff).amount is None
