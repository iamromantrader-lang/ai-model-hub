from pathlib import Path

import pytest

from ai_model_hub.config import Mode, Settings, load_settings
from ai_model_hub.main import main
from ai_model_hub.ui.menu import Application


@pytest.fixture
def isolated_main(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for key in Settings.model_fields:
        monkeypatch.delenv(key.upper(), raising=False)
    observed = []
    monkeypatch.setattr(Application, "run", lambda self: observed.append(self.settings) or 0)
    return observed


def test_main_reads_local_env(tmp_path, isolated_main):
    (tmp_path / ".env").write_text(
        "PROXYAPI_API_KEY=fake-openai-key\n"
        "OPENAI_BASE_URL=https://openai.example.invalid\n"
        "ANTHROPIC_BASE_URL=https://anthropic.example.invalid\n"
        "ANTHROPIC_API_KEY=fake-anthropic-key\n"
        "STANDARD_MODEL=fake-standard-model\n"
        "THINKING_MODEL=fake-thinking-model\n",
        encoding="utf-8",
    )

    assert main() == 0
    assert len(isolated_main) == 1
    settings = isolated_main[0]
    assert settings.proxyapi_api_key.get_secret_value() == "fake-openai-key"
    assert settings.openai_base_url == "https://openai.example.invalid"
    assert settings.anthropic_base_url == "https://anthropic.example.invalid"
    assert settings.anthropic_api_key.get_secret_value() == "fake-anthropic-key"
    assert settings.standard_model == "fake-standard-model"
    assert settings.thinking_model == "fake-thinking-model"
    settings.require_provider(Mode.STANDARD)
    settings.require_provider(Mode.THINKING)


def test_main_without_env(isolated_main):
    assert main() == 0
    assert len(isolated_main) == 1
    assert isolated_main[0].thinking_model == ""
    assert isolated_main[0].anthropic_api_key.get_secret_value() == ""


def test_environment_and_overrides_win(tmp_path, isolated_main, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("THINKING_MODEL=file-model\n", encoding="utf-8")
    monkeypatch.setenv("THINKING_MODEL", "environment-model")

    assert main() == 0
    assert isolated_main[0].thinking_model == "environment-model"
    assert load_settings(Path(".env"), {"thinking_model": "override-model"}).thinking_model == "override-model"
