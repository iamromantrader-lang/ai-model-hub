import json
from decimal import Decimal, InvalidOperation

from ai_model_hub.db.connection import Database
from ai_model_hub.services.limits import ControlMode, Limits, SpendingLimitError


class PreferencesRepository:
    def __init__(self, database: Database):
        self.database = database

    def get(self, name: str) -> str | None:
        with self.database.connect() as connection:
            row = connection.execute("SELECT value FROM local_settings WHERE name = ?", (name,)).fetchone()
        return row[0] if row else None

    def set(self, name: str, value: str) -> None:
        with self.database.connect() as connection:
            connection.execute("INSERT INTO local_settings VALUES (?, ?) "
                               "ON CONFLICT(name) DO UPDATE SET value = excluded.value", (name, value))

    def limits(self) -> Limits | None:
        value = self.get("limits")
        if value is None:
            return None
        try:
            item = json.loads(value)
            if not isinstance(item, dict):
                raise ValueError
            if "mode" not in item and any(item.get(key) is not None
                                           for key in ("daily", "monthly", "per_request")):
                raise SpendingLimitError("Старые лимиты требуют явного выбора режима")
            return Limits(
                item["currency"],
                *(Decimal(item[key]) if item.get(key) is not None else None
                  for key in ("daily", "monthly", "per_request")),
                mode=ControlMode(item.get("mode", "disabled")),
                reserve=Decimal(item.get("reserve", "0.30")),
            )
        except (ValueError, KeyError, TypeError, InvalidOperation) as error:
            if isinstance(error, SpendingLimitError):
                raise
            raise SpendingLimitError("Локальные настройки лимитов повреждены") from None

    def set_limits(self, limits: Limits) -> None:
        item = {key: str(value) if value is not None else None
                for key, value in vars(limits).items()}
        self.set("limits", json.dumps(item, ensure_ascii=False))
