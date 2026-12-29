import logging
import sqlite3

from rich.console import Console

from ai_model_hub.config import Mode, Settings
from ai_model_hub.db.connection import Database
from ai_model_hub.db.repository import Conversation
from ai_model_hub.services.conversations import ConversationService
from ai_model_hub.ui.dialog import run_dialog
from ai_model_hub.ui.input import InputReader
from ai_model_hub.ui.output import show_conversations, show_menu
from ai_model_hub.ui.stats import show_stats
from ai_model_hub.prompts.catalog import CATALOG
from ai_model_hub.services.limits import ControlMode, Limits, SpendingLimitError
from decimal import Decimal


LOG = logging.getLogger(__name__)


class Application:
    def __init__(self, settings: Settings, service: ConversationService,
                 console: Console | None = None, reader: InputReader | None = None):
        self.settings = settings
        self.service = service
        self.console = console or Console()
        self.reader = reader or InputReader()
        self.mode = settings.default_mode
        self.show_reasoning = True

    def choose_dialog(self, archived: bool = False) -> Conversation | None:
        items = [item for item in self.service.list(True) if item.archived == archived]
        if not items:
            self.console.print("Диалогов нет", style="yellow")
            return None
        page = 0
        while True:
            show_conversations(self.console, items, page)
            value = self.reader.ask("Номер, n далее, p назад, Enter назад: ").lower()
            if not value:
                return None
            if value == "n":
                page = min(page + 1, (len(items) - 1) // 10)
                continue
            if value == "p":
                page = max(page - 1, 0)
                continue
            if value.isdigit() and page * 10 < int(value) <= min((page + 1) * 10, len(items)):
                return items[int(value) - 1]
            self.console.print("Неверный номер", style="yellow")

    def manage(self, archived: bool = False) -> None:
        item = self.choose_dialog(archived)
        if item is None:
            return
        command = self.reader.ask("o открыть, r переименовать, a архивировать, u восстановить, d удалить: ").lower()
        if command == "o":
            self.show_reasoning = run_dialog(self.console, self.reader, self.service, item.id, self.show_reasoning)
        elif command == "r":
            title = self.reader.ask("Новое название: ")
            if title:
                self.service.rename(item.id, title)
        elif command == "a" and not item.archived:
            self.service.archive(item.id)
        elif command == "u" and item.archived:
            self.service.restore(item.id)
        elif command == "d":
            if self.reader.ask("Для удаления введите УДАЛИТЬ: ") == "УДАЛИТЬ":
                self.service.delete(item.id)
                self.console.print("Диалог удалён", style="green")
            else:
                self.console.print("Удаление отменено", style="yellow")
        else:
            self.console.print("Действие отменено", style="yellow")

    def settings_screen(self) -> None:
        try:
            limits = self.service.preferences.limits()
        except SpendingLimitError as error:
            self.console.print(str(error), style="yellow")
            limits = None
        tariff = self.service.tariffs.get(
            "anthropic" if self.mode.value == "thinking" else "openai",
            self.settings.thinking_model if self.mode.value == "thinking" else self.settings.standard_model,
        )
        self.console.print(
            f"Режим: {self.mode.value}; размышления: {'видны' if self.show_reasoning else 'скрыты'}; "
            f"сообщений: {self.service.context.max_messages}; символов: {self.service.context.max_chars}. "
            f"примерный вход: {self.service.context.max_input_tokens}; "
            f"бюджет thinking: {self.service.settings.thinking_budget_tokens}. "
            "Параметры контекста действуют только в текущем сеансе."
        )
        self.console.print(f"Валюта тарифа: {tariff.currency if tariff else 'Тариф не настроен'}; "
                           f"контроль: {limits.mode.value if limits else 'disabled'}; "
                           f"запас: {limits.reserve if limits else Decimal('0.30')}. "
                           "Денежные лимиты сохраняются локально.")
        command = self.reader.ask("m режим, t размышления, h сообщения, c символы, i примерный вход, b бюджет, l лимиты, Enter назад: ").lower()
        if command == "m":
            self.mode = self.reader.mode()
        elif command == "t":
            self.show_reasoning = not self.show_reasoning
        elif command == "l":
            mode_value = self.reader.ask("Контроль [disabled/estimated/strict]: ").lower()
            try:
                control = ControlMode(mode_value)
            except ValueError:
                raise ValueError("Выберите disabled, estimated или strict") from None
            if control == ControlMode.DISABLED:
                self.service.preferences.set_limits(Limits((limits.currency if limits else "USD")))
            else:
                currency = self.reader.ask("Валюта тарифа: ").upper()
                if tariff and tariff.currency != currency:
                    raise ValueError("Валюта тарифа не совпадает с валютой лимита")
                def amount(name):
                    value = self.reader.ask(name)
                    try:
                        return Decimal(value) if value else None
                    except Exception:
                        raise ValueError("Некорректная денежная сумма") from None
                daily = amount("Дневной лимит: ")
                monthly = amount("Месячный лимит: ")
                per_request = amount("Лимит запроса: ")
                reserve = amount("Дополнительный запас, например 0.30 [Enter: 0.30]: ")
                selected = Limits(currency, daily, monthly, per_request, control,
                                  reserve if reserve is not None else Decimal("0.30"))
                self.service.preferences.set_limits(selected)
                if control == ControlMode.ESTIMATED:
                    self.console.print("Оценочный режим не гарантирует соблюдение бюджета", style="yellow")
        elif command in ("h", "c", "i", "b"):
            value = self.reader.ask("Новое ограничение: ")
            if not value.isdigit() or (command in ("c", "i", "b") and int(value) == 0):
                raise ValueError("Укажите допустимое число")
            if command == "h":
                self.service.context.max_messages = int(value)
            elif command == "c":
                self.service.context.max_chars = int(value)
            elif command == "i":
                self.service.context.max_input_tokens = int(value)
            else:
                self.service.settings = self.service.settings.model_copy(update={"thinking_budget_tokens": int(value)})

    def run(self) -> int:
        try:
            while True:
                try:
                    self.mode = self.reader.mode()
                    break
                except ValueError as error:
                    self.console.print(str(error), style="yellow")
            while True:
                show_menu(self.console, self.mode, self.settings, True)
                choice = self.reader.ask("Пункт меню: ")
                try:
                    if choice == "1":
                        title = self.reader.ask("Название диалога: ") or "Новый диалог"
                        prompt = self.reader.ask("Системный промпт (можно пустой): ")
                        for role in CATALOG:
                            self.console.print(f"{role.id}: {role.name}. {role.description}")
                        role_id = self.reader.ask("Специализация [Enter: универсальная]: ") or "general"
                        item = self.service.create(title, prompt, self.mode, role_id)
                        self.show_reasoning = run_dialog(self.console, self.reader, self.service, item.id, self.show_reasoning)
                    elif choice == "2":
                        item = self.choose_dialog()
                        if item:
                            self.show_reasoning = run_dialog(self.console, self.reader, self.service, item.id, self.show_reasoning)
                    elif choice == "3":
                        self.manage()
                    elif choice == "4":
                        self.manage(True)
                    elif choice == "5":
                        self.mode = self.reader.mode()
                    elif choice == "6":
                        show_stats(self.console, self.service.repository.database)
                    elif choice == "7":
                        self.settings_screen()
                    elif choice == "8":
                        return 0
                    else:
                        self.console.print("Неизвестный пункт меню", style="yellow")
                except (ValueError, LookupError) as error:
                    self.console.print(str(error), style="red")
                except sqlite3.Error as error:
                    LOG.error("Ошибка базы данных в меню: %s", type(error).__name__)
                    self.console.print("Ошибка базы данных. Операция не выполнена", style="red")
                except Exception as error:
                    LOG.error("Непредвиденная ошибка интерфейса: %s", type(error).__name__)
                    self.console.print("Не удалось выполнить действие", style="red")
        except (KeyboardInterrupt, EOFError):
            self.console.print("Работа завершена")
            return 0
