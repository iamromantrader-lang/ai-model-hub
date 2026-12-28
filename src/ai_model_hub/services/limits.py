from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal

from ai_model_hub.services.costs import Tariff


class SpendingLimitError(ValueError):
    pass


@dataclass(frozen=True)
class Limits:
    currency: str
    daily: Decimal | None = None
    monthly: Decimal | None = None
    per_request: Decimal | None = None

    @property
    def active(self) -> bool:
        return any(value is not None for value in (self.daily, self.monthly, self.per_request))


class LimitChecker:
    def __init__(self, limits: Limits):
        self.limits = limits

    def check(self, tariff: Tariff | None, input_estimate: int | None, max_output: int,
              spent_day: Decimal | None, spent_month: Decimal | None) -> str | None:
        if not self.limits.active:
            return None
        if tariff is None or tariff.currency != self.limits.currency or input_estimate is None:
            raise SpendingLimitError("Лимит включён, но стоимость запроса невозможно надёжно оценить")
        if input_estimate < 0 or max_output < 0 or spent_day is None or spent_month is None:
            raise SpendingLimitError("Лимит включён, но доступный остаток неизвестен")
        if tariff.cache_creation_price is not None or tariff.cache_read_price is not None:
            input_price = max(tariff.input_price, tariff.cache_creation_price or 0,
                              tariff.cache_read_price or 0)
        else:
            input_price = tariff.input_price
        maximum = (Decimal(input_estimate) * input_price +
                   Decimal(max_output) * tariff.output_price) / Decimal(tariff.unit_tokens)
        checks = ((self.limits.per_request, maximum), (self.limits.daily, spent_day + maximum),
                  (self.limits.monthly, spent_month + maximum))
        if any(limit is not None and value > limit for limit, value in checks):
            raise SpendingLimitError("Денежный лимит исчерпан или запрос превысит его")
        if any(limit is not None and value >= limit * Decimal("0.8") for limit, value in checks):
            return "Приближение к денежному лимиту"
        return None
