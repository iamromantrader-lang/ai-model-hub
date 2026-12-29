import re

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from ai_model_hub.config import Mode, Settings
from ai_model_hub.core.models import ModelResponse
from ai_model_hub.db.repository import Conversation
from ai_model_hub.prompts.catalog import get_specialization


CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def safe_text(value: str) -> str:
    return CONTROL.sub(lambda match: "\\u%04x" % ord(match.group()), value)


def mode_name(mode: Mode) -> str:
    return "Claude" if mode == Mode.THINKING else "OpenAI"


def model_id(mode: Mode, settings: Settings) -> str:
    return (settings.thinking_model if mode == Mode.THINKING else settings.standard_model) or "не настроена"


def show_menu(console: Console, mode: Mode, settings: Settings, db_ok: bool) -> None:
    console.print(Panel(f"Режим: {mode.value} | Поставщик: {mode_name(mode)} | База: {'доступна' if db_ok else 'недоступна'}",
                        title="AI Model Hub 1.0.0", border_style="cyan"))
    for number, name in enumerate(("Новый диалог", "Продолжить диалог", "История диалогов",
                                   "Архив диалогов", "Выбор AI-модели", "Статистика токенов",
                                   "Настройки", "Выход"), 1):
        console.print(f"{number}. {name}")


def show_conversations(console: Console, conversations: list[Conversation], page: int = 0,
                       page_size: int = 10) -> None:
    table = Table(title="Диалоги", show_lines=False)
    for column in ("№", "Название", "Режим", "Изменён"):
        table.add_column(column)
    start = page * page_size
    for number, item in enumerate(conversations[start:start + page_size], start + 1):
        date, time = item.updated_at[:10], item.updated_at[11:16]
        date = ".".join(reversed(date.split("-")))
        table.add_row(str(number), Text(safe_text(item.title)), item.mode.value, f"{date} {time}")
    console.print(table)


def show_dialog_header(console: Console, conversation: Conversation, settings: Settings) -> None:
    role = get_specialization(conversation.specialization_id).name if conversation.specialization_id else "Свой промпт"
    console.print(Panel(
        Text(f"Специализация: {role} | Режим: {conversation.mode.value} | Поставщик: {mode_name(conversation.mode)} | "
        f"Модель: {safe_text(model_id(conversation.mode, settings))}"),
        title=Text(safe_text(conversation.title)), border_style="magenta" if conversation.mode == Mode.THINKING else "cyan",
    ))


def show_user(console: Console, value: str) -> None:
    console.print(Panel(Text(safe_text(value)), title="Вы", border_style="cyan"))


def show_response(console: Console, response: ModelResponse, show_reasoning: bool = True) -> None:
    if show_reasoning and response.reasoning_blocks:
        for block in response.reasoning_blocks:
            console.print(Panel(Text(safe_text(block)), title="Доступные размышления", border_style="magenta"))
    console.print(Panel(Markdown(safe_text(response.text)), title="Ассистент", border_style="green"))
    if response.usage:
        usage = response.usage
        values = ("Входящие", usage.input_tokens), ("Исходящие", usage.output_tokens), (
            "Всего", usage.total_tokens), ("Создание кеша", usage.cache_creation_tokens), (
            "Чтение кеша", usage.cache_read_tokens)
        console.print(Text(safe_text(" | ".join(
            f"{name}: {value if type(value) is int and 0 <= value <= 2**63 - 1 else 'нет данных'}"
            for name, value in values))))
