from datetime import datetime
from decimal import Decimal

from ai_model_hub.db.connection import Database


class UsageRepository:
    def __init__(self, database: Database):
        self.database = database

    def spent(self, currency: str, start: str, end: str) -> Decimal | None:
        with self.database.connect() as connection:
            rows = connection.execute(
                "SELECT estimated_cost, cost_currency FROM token_usage "
                "WHERE requested_at >= ? AND requested_at < ?", (start, end),
            ).fetchall()
        if any(row[0] is None or row[1] != currency for row in rows):
            return None
        try:
            values = [Decimal(row[0]) for row in rows]
        except Exception:
            return None
        if any(not value.is_finite() or value < 0 for value in values):
            return None
        return sum(values, Decimal(0))
