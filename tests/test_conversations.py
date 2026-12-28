import sqlite3
from unittest.mock import Mock

import pytest

from ai_model_hub.config import Mode, Settings
from ai_model_hub.core.models import ModelResponse, TokenUsage
from ai_model_hub.db.connection import Database
from ai_model_hub.db.repository import ConversationRepository
from ai_model_hub.services.context import ContextTooLargeError
from ai_model_hub.services.conversations import ConversationService


@pytest.fixture
def setup(tmp_path):
    path = tmp_path / "data.db"
    database = Database(path)
    repository = ConversationRepository(database)
    provider = Mock()
    provider.generate.return_value = ModelResponse("Ответ", "модель", usage=TokenUsage(2, 3))
    modes = []
    def factory(mode, settings):
        modes.append(mode)
        return provider
    service = ConversationService(repository, Settings(), factory)
    return path, repository, service, provider, modes


def test_schema_and_restart(setup):
    path, repository, service, _, _ = setup
    item = service.create("Тест")
    assert item.mode == Mode.THINKING
    assert Database(path).path == path
    assert ConversationRepository(Database(path)).get(item.id).title == "Тест"
    with Database(path).connect() as connection:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == 1
        assert connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1


def test_management_and_isolation(setup):
    _, repository, service, _, _ = setup
    first = service.create("Первый")
    second = service.create("Второй")
    assert len(service.list()) == 2
    assert service.rename(first.id, "Новое").title == "Новое"
    assert service.archive(first.id).archived
    assert len(service.list()) == 1
    assert service.restore(first.id).archived is False
    service.send(first.id, "Вопрос")
    assert len(service.history(first.id)) == 2
    assert service.history(second.id) == ()
    service.delete(first.id)
    with pytest.raises(LookupError):
        service.open(first.id)
    assert service.open(second.id).id == second.id
    with repository.database.connect() as connection:
        assert connection.execute("SELECT COUNT(*) FROM messages").fetchone()[0] == 0
        assert connection.execute("SELECT COUNT(*) FROM token_usage").fetchone()[0] == 0


def test_context_switch_and_usage(setup):
    path, repository, service, provider, modes = setup
    item = service.create("Тест", "Правило")
    service.send(item.id, "Первый", "one")
    service.change_mode(item.id, Mode.NORMAL)
    service.send(item.id, "Второй", "two")
    assert modes == [Mode.THINKING, Mode.NORMAL]
    sent = provider.generate.call_args.args[0]
    assert [message.role for message in sent.messages] == ["system", "user", "assistant", "user"]
    assert sent.messages[-1].content == "Второй"
    assert sent.mode == Mode.NORMAL
    assert [message.content for message in service.history(item.id)] == ["Первый", "Ответ", "Второй", "Ответ"]
    with Database(path).connect() as connection:
        rows = connection.execute("SELECT input_tokens, output_tokens, cache_read_tokens FROM token_usage").fetchall()
    assert [(row[0], row[1], row[2]) for row in rows] == [(2, 3, None), (2, 3, None)]
    provider.close.assert_called()


def test_trim_keeps_database(setup):
    _, _, service, provider, _ = setup
    service.context.max_messages = 2
    item = service.create("Тест", "Правило")
    service.send(item.id, "Один")
    service.send(item.id, "Два")
    service.send(item.id, "Три")
    sent = provider.generate.call_args.args[0]
    assert [message.content for message in sent.messages] == ["Правило", "Два", "Ответ", "Три"]
    assert len(service.history(item.id)) == 6


def test_too_large_and_provider_error(setup):
    _, _, service, provider, _ = setup
    item = service.create("Тест", "Правило")
    service.context.max_chars = 10
    with pytest.raises(ContextTooLargeError):
        service.send(item.id, "Очень длинный пользовательский запрос")
    assert provider.generate.call_count == 0
    service.context.max_chars = 100
    provider.generate.side_effect = RuntimeError("Ошибка поставщика")
    with pytest.raises(RuntimeError):
        service.send(item.id, "Вопрос")
    assert service.history(item.id) == ()
    provider.close.assert_called_once()


def test_duplicate_and_rollback(setup):
    path, repository, service, provider, _ = setup
    item = service.create("Тест")
    service.send(item.id, "Вопрос", "same")
    assert service.send(item.id, "Вопрос", "same") is None
    assert provider.generate.call_count == 1
    other = service.create("Другой")
    with pytest.raises(ValueError):
        service.send(other.id, "Вопрос", "same")
    with Database(path).connect() as connection:
        connection.execute("CREATE TRIGGER reject_usage BEFORE INSERT ON token_usage BEGIN SELECT RAISE(FAIL, 'reject'); END")
    with pytest.raises(sqlite3.IntegrityError):
        repository.save_exchange(item.id, "failed", "Не сохранять", ModelResponse("Ответ", "м", usage=TokenUsage()), "openai")
    assert len(service.history(item.id)) == 2


def test_parameterized_and_no_reasoning(setup):
    path, repository, service, provider, _ = setup
    item = service.create("' OR 1=1 --")
    other = service.create("Другой")
    provider.generate.return_value = ModelResponse("Ответ", "модель", reasoning_blocks=("секретное рассуждение",))
    service.send(item.id, "Текст")
    assert len(service.list()) == 2
    assert service.history(other.id) == ()
    with Database(path).connect() as connection:
        dump = "\n".join(connection.iterdump())
    assert "секретное рассуждение" not in dump
