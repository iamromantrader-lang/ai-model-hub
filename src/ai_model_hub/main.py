import logging
import sqlite3
from pathlib import Path

from rich.console import Console

from ai_model_hub.config import load_settings
from ai_model_hub.db.connection import Database
from ai_model_hub.db.repository import ConversationRepository
from ai_model_hub.services.conversations import ConversationService
from ai_model_hub.ui.menu import Application


def main() -> int:
    console = Console()
    try:
        settings = load_settings(Path(".env"))
        service = ConversationService(ConversationRepository(Database(settings.sqlite_path)), settings)
        return Application(settings, service, console).run()
    except (ValueError, sqlite3.Error, OSError) as error:
        logging.getLogger(__name__).error("Ошибка запуска: %s", type(error).__name__)
        console.print("Не удалось открыть базу данных или настройки", style="red")
        return 2
    except Exception as error:
        logging.getLogger(__name__).error("Непредвиденная ошибка запуска: %s", type(error).__name__)
        console.print("Не удалось запустить приложение", style="red")
        return 2
