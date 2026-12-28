from datetime import datetime, timezone
from decimal import Decimal

from rich.console import Console
from rich.table import Table

from ai_model_hub.db.connection import Database
from ai_model_hub.db.preferences import PreferencesRepository


def show_stats(console: Console, database: Database, conversation_id: str | None = None) -> None:
    with database.connect() as connection:
        rows = connection.execute(
            "SELECT provider, model_id, input_tokens, output_tokens, cache_creation_tokens, "
            "cache_read_tokens, estimated_cost, cost_currency, requested_at "
            "FROM token_usage WHERE (? IS NULL OR conversation_id = ?)",
            (conversation_id, conversation_id),
        ).fetchall()
    now = datetime.now(timezone.utc)
    groups = (("Все запросы", rows),
              ("Сегодня", [row for row in rows if row["requested_at"][:10] == now.date().isoformat()]),
              ("Этот месяц", [row for row in rows if row["requested_at"][:7] == now.strftime("%Y-%m")]))
    table = Table(title="Статистика токенов")
    for name in ("Период", "Поставщик", "Модель", "Запросов", "Входящие", "Исходящие",
                 "Создание кеша", "Чтение кеша", "Расчётная стоимость"):
        table.add_column(name)
    def total(selected, key):
        values = [row[key] for row in selected if row[key] is not None]
        return str(sum(values)) if values and len(values) == len(selected) else "нет данных"
    for period, selected_rows in groups:
        for provider, model in sorted({(row["provider"], row["model_id"]) for row in selected_rows}):
            selected = [row for row in selected_rows if row["provider"] == provider and row["model_id"] == model]
            currencies = {row["cost_currency"] for row in selected if row["estimated_cost"] is not None}
            cost = "Тариф не настроен"
            if len(currencies) == 1 and all(row["estimated_cost"] is not None for row in selected):
                cost = f"{sum((Decimal(row['estimated_cost']) for row in selected), Decimal(0))} {next(iter(currencies))} (оценка)"
            table.add_row(period, provider, model, str(len(selected)), total(selected, "input_tokens"),
                          total(selected, "output_tokens"), total(selected, "cache_creation_tokens"),
                          total(selected, "cache_read_tokens"), cost)
    console.print(table)
    if any(row["input_tokens"] is None or row["output_tokens"] is None for row in rows):
        console.print("Часть показателей: нет данных")
    limits = PreferencesRepository(database).limits()
    if limits and limits.active:
        console.print(f"Локальные лимиты {limits.currency}: день {limits.daily}, месяц {limits.monthly}, запрос {limits.per_request}")
