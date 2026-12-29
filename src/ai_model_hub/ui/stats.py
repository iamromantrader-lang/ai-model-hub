from datetime import datetime, timedelta, timezone
from decimal import Decimal

from rich.console import Console
from rich.table import Table
from rich.text import Text
from ai_model_hub.ui.output import safe_text

from ai_model_hub.db.connection import Database
from ai_model_hub.db.preferences import PreferencesRepository
from ai_model_hub.db.usage import UsageRepository


def show_stats(console: Console, database: Database, conversation_id: str | None = None,
               current_time: datetime | None = None) -> None:
    with database.connect() as connection:
        rows = connection.execute(
            "SELECT provider, model_id, input_tokens, output_tokens, cache_creation_tokens, "
            "cache_read_tokens, estimated_cost, cost_currency, requested_at "
            "FROM token_usage WHERE (? IS NULL OR conversation_id = ?)",
            (conversation_id, conversation_id),
        ).fetchall()
    now = current_time or datetime.now(timezone.utc)
    groups = (("Все запросы", rows),
              ("Сегодня", [row for row in rows if row["requested_at"][:10] == now.date().isoformat()]),
              ("Этот месяц", [row for row in rows if row["requested_at"][:7] == now.strftime("%Y-%m")]))
    title = "Статистика токенов: текущий диалог" if conversation_id is not None else "Статистика токенов: все диалоги"
    table = Table(title=title, show_lines=True)
    for name in ("Период", "Поставщик / модель", "Запросов", "Показатели"):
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
            indicators = (f"вход {total(selected, 'input_tokens')}, выход {total(selected, 'output_tokens')}\n"
                          f"кеш создание {total(selected, 'cache_creation_tokens')}, "
                          f"чтение {total(selected, 'cache_read_tokens')}\n{cost}")
            table.add_row(period, Text(safe_text(f"{provider} / {model}")), str(len(selected)), Text(safe_text(indicators)))
    console.print(table)
    if any(row["input_tokens"] is None or row["output_tokens"] is None for row in rows):
        console.print("Часть показателей: нет данных")
    limits = PreferencesRepository(database).limits()
    if limits and limits.active:
        console.print(f"Локальные лимиты {limits.currency}: день {limits.daily}, месяц {limits.monthly}, "
                      f"запрос {limits.per_request}; режим {limits.mode.value}; запас {limits.reserve}")
        day = now.replace(hour=0, minute=0, second=0, microsecond=0)
        month = day.replace(day=1)
        next_month = (month.replace(year=month.year + 1, month=1) if month.month == 12
                      else month.replace(month=month.month + 1))
        usage = UsageRepository(database)
        for name, amount, start, end in (
            ("День", limits.daily, day, day + timedelta(days=1)),
            ("Месяц", limits.monthly, month, next_month),
        ):
            if amount is not None:
                spent = usage.spent(limits.currency, start.isoformat(), end.isoformat())
                remaining = "неизвестен" if spent is None else str(amount - spent)
                console.print(f"Остаток {name.lower()}: {remaining} {limits.currency}")
