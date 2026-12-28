from decimal import Decimal
from io import StringIO
from unittest.mock import Mock

from rich.console import Console

from ai_model_hub.config import Settings
from ai_model_hub.db.connection import Database
from ai_model_hub.db.preferences import PreferencesRepository
from ai_model_hub.db.repository import ConversationRepository
from ai_model_hub.services.conversations import ConversationService
from ai_model_hub.services.costs import Tariff, TariffCatalog
from ai_model_hub.services.limits import ControlMode
from ai_model_hub.ui.input import InputReader
from ai_model_hub.ui.menu import Application


def test_settings_modes_persist(tmp_path):
    settings = Settings(sqlite_path=tmp_path / "data.db", thinking_model="test")
    repo = ConversationRepository(Database(settings.sqlite_path))
    tariff = Tariff("anthropic", "test", "USD", Decimal(1), Decimal(2), 1000, "2026-03-01")
    service = ConversationService(repo, settings, lambda *args: Mock(), TariffCatalog((tariff,)))
    choices = iter(("l", "estimated", "USD", "1", "3", "0.5", "0.40",
                    "l", "strict", "USD", "2", "4", "1", "",
                    "l", "disabled"))
    stream = StringIO()
    app = Application(settings, service, Console(file=stream, width=80, force_terminal=False, color_system=None),
                      InputReader(lambda _: next(choices)))
    app.settings_screen()
    first = PreferencesRepository(Database(settings.sqlite_path)).limits()
    assert first.mode == ControlMode.ESTIMATED and first.reserve == Decimal("0.40")
    assert "не гарантирует" in stream.getvalue()
    app.settings_screen()
    assert service.preferences.limits().mode == ControlMode.STRICT
    app.settings_screen()
    assert service.preferences.limits().mode == ControlMode.DISABLED
    assert "Валюта тарифа: USD" in stream.getvalue()


def test_invalid_settings_do_not_persist(tmp_path):
    settings = Settings(sqlite_path=tmp_path / "data.db")
    service = ConversationService(ConversationRepository(Database(settings.sqlite_path)), settings,
                                  lambda *args: Mock())
    choices = iter(("l", "estimated", "USD", "-1", "", "", ""))
    reader = InputReader(lambda _: next(choices))
    app = Application(settings, service, Console(file=StringIO(), force_terminal=False), reader)
    import pytest
    with pytest.raises(ValueError):
        app.settings_screen()
    assert service.preferences.limits() is None
