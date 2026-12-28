from rich.console import Console
from rich.table import Table

from ai_model_hub.db.connection import Database


def show_stats(console: Console, database: Database, conversation_id: str | None = None) -> None:
    with database.connect() as connection:
        rows = connection.execute(
            "SELECT provider, input_tokens, output_tokens, cache_creation_tokens, cache_read_tokens "
            "FROM token_usage WHERE (? IS NULL OR conversation_id = ?)",
            (conversation_id, conversation_id),
        ).fetchall()
    table = Table(title="Статистика токенов")
    for name in ("Поставщик", "Входящие", "Исходящие", "Всего", "Создание кеша", "Чтение кеша"):
        table.add_column(name)
    for provider in sorted({row["provider"] for row in rows}):
        selected = [row for row in rows if row["provider"] == provider]
        def total(key):
            values = [row[key] for row in selected if row[key] is not None]
            return sum(values) if values else None
        incoming, outgoing = total("input_tokens"), total("output_tokens")
        combined = incoming + outgoing if incoming is not None and outgoing is not None else None
        values = (incoming, outgoing, combined, total("cache_creation_tokens"), total("cache_read_tokens"))
        table.add_row(provider, *(str(value) if value is not None else "нет данных" for value in values))
    console.print(table)
