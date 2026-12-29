from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from enum import StrEnum

from ai_model_hub.services.costs import Tariff


class SpendingLimitError(ValueError):
    pass


class ControlMode(StrEnum):
    DISABLED = "disabled"
    ESTIMATED = "estimated"
    STRICT = "strict"


@dataclass(frozen=True)
class Limits:
    currency: str
    daily: Decimal | None = None
    monthly: Decimal | None = None
    per_request: Decimal | None = None
    mode: ControlMode = ControlMode.DISABLED
    reserve: Decimal = Decimal("0.30")

    def __post_init__(self) -> None:
        try:
            if not self.currency or len(self.currency) != 3 or not self.currency.isalpha():
                raise ValueError
            if not isinstance(self.mode, ControlMode):
                object.__setattr__(self, "mode", ControlMode(self.mode))
            for value in (self.daily, self.monthly, self.per_request):
                if value is not None and (not value.is_finite() or value < 0):
                    raise ValueError
            if not self.reserve.is_finite() or self.reserve < 0:
                raise ValueError
            if self.mode != ControlMode.DISABLED and all(
                value is None for value in (self.daily, self.monthly, self.per_request)
            ):
                raise ValueError
        except (ValueError, InvalidOperation, AttributeError):
            raise ValueError("Некорректные настройки денежного лимита") from None

    @property
    def active(self) -> bool:
        return self.mode != ControlMode.DISABLED


@dataclass(frozen=True)
class LimitDecision:
    estimated_cost: Decimal | None
    warning: str | None


class LimitChecker:
    def __init__(self, limits: Limits):
        self.limits = limits

    def check(self, tariff: Tariff | None, input_estimate: int | None, max_output: int,
              spent_day: Decimal | None, spent_month: Decimal | None,
              *, verified_upper_bound: bool = False) -> LimitDecision:
        limits = self.limits
        if not limits.active:
            return LimitDecision(None, None)
        if tariff is None:
            raise SpendingLimitError("Тариф не настроен")
        if tariff.currency != limits.currency:
            raise SpendingLimitError("Валюта тарифа не совпадает с валютой лимита")
        if limits.mode == ControlMode.STRICT and not verified_upper_bound:
            raise SpendingLimitError("Для строгого контроля нет подтверждённой верхней границы")
        if input_estimate is None or input_estimate < 0 or max_output < 0:
            raise SpendingLimitError("Недостаточно данных для оценки стоимости")
        if ((limits.daily is not None and spent_day is None) or
                (limits.monthly is not None and spent_month is None)):
            raise SpendingLimitError("Доступный остаток неизвестен из-за неоценённых расходов")
        input_price = max(tariff.input_price, tariff.cache_creation_price or Decimal(0),
                          tariff.cache_read_price or Decimal(0))
        amount = (Decimal(input_estimate) * input_price +
                  Decimal(max_output) * tariff.output_price) / Decimal(tariff.unit_tokens)
        if limits.mode == ControlMode.ESTIMATED:
            amount *= Decimal(1) + limits.reserve
        checks = ((limits.per_request, amount),
                  (limits.daily, (spent_day or Decimal(0)) + amount),
                  (limits.monthly, (spent_month or Decimal(0)) + amount))
        if any(limit is not None and value > limit for limit, value in checks):
            raise SpendingLimitError("Денежный лимит исчерпан или запрос превысит его")
        warning = "Оценочный режим не гарантирует соблюдение бюджета" if limits.mode == ControlMode.ESTIMATED else None
        if any(limit is not None and value >= limit * Decimal("0.8") for limit, value in checks):
            warning = "Приближение к денежному лимиту. " + (warning or "")
        return LimitDecision(amount, warning)
