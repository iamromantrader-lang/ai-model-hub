import logging
import sqlite3
from io import StringIO
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from rich.console import Console

from ai_model_hub.api.openai_adapter import (
    ProviderAuthenticationError, ProviderNetworkError, ProviderRateLimitError,
    ProviderResponseError, ProviderServerError, ProviderTimeoutError,
)
from ai_model_hub.config import Mode, Settings
from ai_model_hub.core.models import ModelResponse
from ai_model_hub.db.connection import Database
from ai_model_hub.db.repository import ConversationRepository
from ai_model_hub.main import main
from ai_model_hub.services.conversations import ConversationService
from ai_model_hub.ui.dialog import run_dialog
from ai_model_hub.ui.input import InputReader
from ai_model_hub.ui.menu import Application
from ai_model_hub.ui.output import safe_text, show_conversations, show_dialog_header, show_response, show_user


def interface(tmp_path, answers, provider=None, settings=None, width=48):
    settings = settings or Settings(sqlite_path=tmp_path / "test.db")
    provider = provider or Mock()
    provider.generate.return_value = ModelResponse("Ответ", "модель")
    repository = ConversationRepository(Database(settings.sqlite_path))
    service = ConversationService(repository, settings, lambda mode, config: provider)
    stream = StringIO()
    console = Console(file=stream, width=width, force_terminal=False, color_system=None)
    reader = InputReader(lambda _: next(answers))
    return Application(settings, service, console, reader), provider, stream


@pytest.mark.parametrize("error", [
    ProviderAuthenticationError("Ошибка авторизации"), ProviderRateLimitError("Превышен лимит"),
    ProviderTimeoutError("Истекло время"), ProviderNetworkError("Ошибка сети"),
    ProviderServerError("Ошибка сервера"), ProviderResponseError("Некорректный ответ"),
])
def test_provider_error_recovery(tmp_path, error):
    app, provider, stream = interface(tmp_path, iter(("Вопрос", "/menu")))
    item = app.service.create("Тест")
    provider.generate.side_effect = error
    run_dialog(app.console, app.reader, app.service, item.id)
    assert str(error) in stream.getvalue()
    assert app.service.history(item.id) == ()
    assert provider.generate.call_count == 1
    provider.close.assert_called_once()


@pytest.mark.parametrize("mode", [Mode.THINKING, Mode.NORMAL])
def test_missing_key_keeps_navigation(tmp_path, mode, monkeypatch):
    app, _, stream = interface(tmp_path, iter(("Вопрос", "/menu")))
    app.service.provider_factory = __import__(
        "ai_model_hub.services.provider_selection", fromlist=["select_provider"]
    ).select_provider
    item = app.service.create("Тест", mode=mode)
    run_dialog(app.console, app.reader, app.service, item.id)
    assert "Не заполнена конфигурация" in stream.getvalue()
    assert app.service.history(item.id) == ()
    assert app.service.open(item.id).title == "Тест"


def test_database_read_and_write_errors(tmp_path, caplog):
    app, provider, stream = interface(tmp_path, iter(("", "6", "8")))
    def fail_read(*args):
        raise sqlite3.OperationalError("нет доступа")
    app.service.repository.database.connect = fail_read
    with caplog.at_level(logging.ERROR):
        assert app.run() == 0
    assert "Ошибка базы данных" in stream.getvalue()
    assert "OperationalError" in caplog.text
    app, provider, stream = interface(tmp_path, iter(("Вопрос", "/menu")))
    item = app.service.create("Тест")
    def fail_save(*args):
        raise sqlite3.OperationalError("нет доступа")
    app.service.repository.save_exchange = fail_save
    run_dialog(app.console, app.reader, app.service, item.id)
    assert "не сохранён" in stream.getvalue()
    assert app.service.history(item.id) == ()


def test_unavailable_path(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    settings = Settings(sqlite_path=tmp_path / "missing" / "data.db")
    monkeypatch.setattr("ai_model_hub.main.load_settings", lambda env_file: settings)
    monkeypatch.setattr("ai_model_hub.main.Database", lambda path: (_ for _ in ()).throw(sqlite3.OperationalError("нет доступа")))
    assert main() == 2
    assert "Не удалось открыть базу" in capsys.readouterr().out


def test_terminal_safety_and_markdown(tmp_path):
    app, _, stream = interface(tmp_path, iter(()), width=32)
    hostile = "[bold]\x1b]0;title\x07\x1b[31m\x9b"
    item = app.service.create(hostile)
    show_conversations(app.console, [item])
    show_dialog_header(app.console, item, app.settings)
    show_user(app.console, hostile)
    show_response(app.console, ModelResponse("# Заголовок\n```python\nprint(1)\n```" + hostile, hostile,
                                                 reasoning_blocks=(hostile,)))
    output = stream.getvalue()
    assert "\x1b" not in output and "\x07" not in output and "\x9b" not in output
    assert "\\u001b" in output
    assert "[bold]" in output
    assert "Заголовок" in output and "print(1)" in output
    assert safe_text("Первая\nВторая") == "Первая\nВторая"


def test_multiline_unknown_and_pagination(tmp_path):
    reader = InputReader(lambda prompt: {"Вы (/help для команд): ": "/multi", "... ": "/end"}[prompt])
    assert reader.message() == ""
    app, _, stream = interface(tmp_path, iter(("/unknown", "", "/menu")))
    item = app.service.create("Тест")
    for number in range(12):
        app.service.create(str(number))
    run_dialog(app.console, app.reader, app.service, item.id)
    assert "Неизвестная команда" in stream.getvalue()
    assert "Пустой запрос" in stream.getvalue()
    assert app.service.history(item.id) == ()
    stream.truncate(0); stream.seek(0)
    show_conversations(app.console, app.service.list(), page=1)
    assert "Диалоги" in stream.getvalue()


def test_keyboard_interrupt(tmp_path):
    app, _, stream = interface(tmp_path, iter(()))
    app.reader = InputReader(lambda _: (_ for _ in ()).throw(KeyboardInterrupt()))
    assert app.run() == 0
    assert "Работа завершена" in stream.getvalue()
