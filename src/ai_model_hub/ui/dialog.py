import logging
import sqlite3

from rich.console import Console
from rich.text import Text

from ai_model_hub.api.openai_adapter import ProviderError
from ai_model_hub.services.context import ContextTooLargeError
from ai_model_hub.services.limits import SpendingLimitError
from ai_model_hub.services.conversations import ConversationService, PostResponsePersistenceError
from ai_model_hub.ui.input import InputReader
from ai_model_hub.ui.output import safe_text, show_dialog_header, show_response, show_user
from ai_model_hub.ui.stats import show_stats
from ai_model_hub.prompts.catalog import CATALOG


LOG = logging.getLogger(__name__)
HELP = "/role /model /history /rename /clear /thinking /help /menu /exit /multi"


def run_dialog(console: Console, reader: InputReader, service: ConversationService,
               identifier: str, show_reasoning: bool = True) -> bool:
    while True:
        conversation = service.open(identifier)
        show_dialog_header(console, conversation, service.settings)
        value = reader.message()
        if value == "/menu":
            return show_reasoning
        if value == "/exit":
            raise SystemExit(0)
        if value == "/help":
            console.print(HELP)
        elif value == "/clear":
            console.clear()
        elif value == "/thinking":
            show_reasoning = not show_reasoning
            console.print("Отображение размышлений включено" if show_reasoning else "Отображение размышлений выключено")
        elif value == "/role":
            for item in CATALOG:
                console.print(f"{item.id}: {item.name}. {item.description}")
            service.change_specialization(identifier, reader.ask("Идентификатор специализации: "))
        elif value == "/model":
            service.change_mode(identifier, reader.mode())
        elif value == "/rename":
            title = reader.ask("Новое название: ")
            if title:
                service.rename(identifier, title)
        elif value == "/history":
            for message in service.history(identifier):
                show_user(console, message.content) if message.role == "user" else console.print(Text(safe_text(message.content)))
        elif not value:
            console.print("Пустой запрос", style="yellow")
        elif value.startswith("/"):
            console.print("Неизвестная команда", style="yellow")
        else:
            try:
                with console.status("Ожидание ответа", spinner="dots"):
                    response = service.send(identifier, value)
                show_user(console, value)
                if response:
                    show_response(console, response, show_reasoning)
                    try:
                        show_stats(console, service.repository.database, identifier)
                    except sqlite3.Error as error:
                        LOG.error("Ошибка чтения статистики: %s", type(error).__name__)
                        console.print("Ответ сохранён, но статистика недоступна", style="yellow")
                    if service.last_limit_warning:
                        console.print(service.last_limit_warning, style="yellow")
            except PostResponsePersistenceError as error:
                show_response(console, error.response, show_reasoning)
                console.print(str(error), style="red")
            except (ProviderError, ContextTooLargeError, SpendingLimitError) as error:
                console.print(Text(safe_text(str(error))), style="red")
            except sqlite3.Error as error:
                LOG.error("Ошибка базы данных при отправке запроса: %s", type(error).__name__)
                console.print("Ошибка базы данных. Сообщение не сохранено. Ответ поставщика мог быть тарифицирован", style="red")
            except Exception as error:
                LOG.error("Непредвиденная ошибка при отправке запроса: %s", type(error).__name__)
                console.print("Не удалось обработать запрос", style="red")
