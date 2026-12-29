from io import StringIO
from unittest.mock import Mock

import pytest
from rich.console import Console

from ai_model_hub.config import Mode, Settings
from ai_model_hub.core.models import ModelResponse, TokenUsage
from ai_model_hub.db.connection import Database
from ai_model_hub.db.repository import ConversationRepository
from ai_model_hub.services.conversations import ConversationService
from ai_model_hub.ui.input import InputReader
from ai_model_hub.ui.menu import Application
from ai_model_hub.ui.output import safe_text, show_response
from ai_model_hub.ui.stats import show_stats


def make_app(tmp_path, answers, width=80):
    settings = Settings(sqlite_path=tmp_path / "test.db")
    provider = Mock()
    provider.generate.return_value = ModelResponse("**Ответ**", "модель", reasoning_blocks=("Мысль",),
                                                   usage=TokenUsage(2, 3))
    service = ConversationService(ConversationRepository(Database(settings.sqlite_path)),
                                  settings, lambda mode, config: provider)
    stream = StringIO()
    console = Console(file=stream, width=width, force_terminal=False, color_system=None)
    app = Application(settings, service, console, InputReader(answers if callable(answers) else lambda _: next(answers)))
    return app, service, provider, stream


def test_end_to_end_and_restore(tmp_path):
    answers = iter(("", "1", "Тест", "Правило", "", "Вопрос", "/model", "2", "Продолжить",
                    "/menu", "8"))
    app, service, provider, stream = make_app(tmp_path, answers)
    assert app.run() == 0
    item = service.list()[0]
    assert item.mode == Mode.NORMAL
    assert [message.content for message in service.history(item.id)] == ["Вопрос", "**Ответ**", "Продолжить", "**Ответ**"]
    assert [call.args[0].mode for call in provider.generate.call_args_list] == [Mode.THINKING, Mode.NORMAL]
    assert len(ConversationRepository(Database(tmp_path / "test.db")).history(item.id)) == 4
    assert "AI Model Hub 1.0.0" in stream.getvalue()
    assert "Ассистент" in stream.getvalue()


def test_invalid_choice_and_interrupt(tmp_path):
    app, _, _, stream = make_app(tmp_path, iter(("wrong", "", "8")))
    assert app.run() == 0
    assert "Выберите 1 или 2" in stream.getvalue()
    app, _, _, _ = make_app(tmp_path, lambda _: (_ for _ in ()).throw(EOFError()))
    assert app.run() == 0


def test_manage_cancel_and_confirm(tmp_path):
    answers = iter(("", "3", "1", "d", "нет", "3", "1", "d", "УДАЛИТЬ", "8"))
    app, service, _, stream = make_app(tmp_path, answers)
    item = service.create("Тест")
    assert app.run() == 0
    assert service.list() == []
    assert "Удаление отменено" in stream.getvalue()


def test_reasoning_and_control_chars():
    stream = StringIO()
    console = Console(file=stream, width=40, force_terminal=False, color_system=None)
    response = ModelResponse("Текст\x1b[31m", "м", reasoning_blocks=("Скрываемая мысль",))
    show_response(console, response, False)
    assert "Скрываемая мысль" not in stream.getvalue()
    assert "\\u001b" in stream.getvalue()
    assert "\x1b" not in stream.getvalue()
    assert safe_text("a\x07b") == "a\\u0007b"


def test_stats_missing(tmp_path):
    app, service, provider, stream = make_app(tmp_path, lambda _: (_ for _ in ()).throw(EOFError()))
    item = service.create("Тест")
    provider.generate.return_value = ModelResponse("Ответ", "м", usage=TokenUsage())
    service.send(item.id, "Вопрос")
    show_stats(app.console, service.repository.database, item.id)
    assert "нет данных" in stream.getvalue()


def test_stats_labels_show_current_scope(tmp_path):
    app, service, _, stream = make_app(tmp_path, lambda _: "", width=120)
    first = service.create("Первый")
    second = service.create("Второй")
    for item in (first, second):
        service.repository.save_exchange(item.id, item.id, "Вопрос",
                                         ModelResponse("Ответ", "м", usage=TokenUsage(1, 2)), "openai")
    show_stats(app.console, service.repository.database, first.id)
    local_output = stream.getvalue()
    assert "текущий диалог" in local_output
    assert "все диалоги" not in local_output
    stream.seek(0)
    stream.truncate()
    show_stats(app.console, service.repository.database)
    assert "все диалоги" in stream.getvalue()


def test_commands_and_archive(tmp_path):
    answers = iter(("", "1", "Тест", "", "", "/thinking", "/help", "/clear", "/rename", "Новое", "/menu",
                    "3", "1", "a", "4", "1", "u", "8"))
    app, service, _, _ = make_app(tmp_path, answers)
    assert app.run() == 0
    assert service.list()[0].title == "Новое"
    assert service.list()[0].archived is False
    assert app.show_reasoning is False
