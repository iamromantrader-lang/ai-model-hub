import importlib

import pytest
from pydantic import ValidationError

from ai_model_hub.config import Mode, load_settings
from ai_model_hub.core.models import Message, ModelRequest, ModelResponse
from ai_model_hub.main import main


def test_defaults():
    assert load_settings().default_mode is Mode.THINKING


def test_standard():
    assert load_settings(overrides={"default_mode": "standard"}).default_mode is Mode.STANDARD


@pytest.mark.parametrize("override", [{"request_timeout": 0}, {"default_mode": "wrong"}, {"log_level": "wrong"}])
def test_invalid(override):
    with pytest.raises(ValidationError):
        load_settings(overrides=override)


def test_secret_repr():
    settings = load_settings(overrides={"proxyapi_api_key": "private-test-value"})
    assert "private-test-value" not in repr(settings)
    assert "private-test-value" not in str(settings)


def test_provider_required():
    with pytest.raises(ValueError, match="конфигурация"):
        load_settings().require_provider(Mode.THINKING)


def test_imports():
    for name in ("api", "core", "services", "db", "ui", "prompts"):
        importlib.import_module(f"ai_model_hub.{name}")
    assert ModelRequest((Message("user", "Тест"),)).mode is Mode.THINKING
    assert ModelResponse("Ответ", "модель").usage is None


def test_entrypoint(capsys, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    choices = iter(("", "8"))
    monkeypatch.setattr("builtins.input", lambda _: next(choices))
    assert main() == 0
    assert "thinking" in capsys.readouterr().out
