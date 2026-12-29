import json
from dataclasses import asdict, dataclass
from decimal import Decimal
from pathlib import Path

from ai_model_hub.core.models import TokenUsage


@dataclass(frozen=True)
class Tariff:
    provider: str
    model_id: str
    currency: str
    input_price: Decimal
    output_price: Decimal
    unit_tokens: int
    valid_date: str
    cache_creation_price: Decimal | None = None
    cache_read_price: Decimal | None = None

    def __post_init__(self):
        prices = (self.input_price, self.output_price, self.cache_creation_price, self.cache_read_price)
        if (type(self.unit_tokens) is not int or self.unit_tokens <= 0 or not isinstance(self.currency, str) or len(self.currency) != 3 or
                not self.currency.isascii() or not self.currency.isalpha() or
                any(value is not None and (not isinstance(value, Decimal) or
                    not value.is_finite() or value < 0) for value in prices) or
                self.input_price is None or self.output_price is None):
            raise ValueError("Некорректный тариф")

    def snapshot(self) -> str:
        return json.dumps({key: str(value) if isinstance(value, Decimal) else value
                           for key, value in asdict(self).items()}, ensure_ascii=False)


class TariffCatalog:
    def __init__(self, tariffs: tuple[Tariff, ...] = ()):
        self.tariffs = {(tariff.provider, tariff.model_id): tariff for tariff in tariffs}

    def get(self, provider: str, model_id: str) -> Tariff | None:
        return self.tariffs.get((provider, model_id))

    @classmethod
    def from_file(cls, path: Path) -> "TariffCatalog":
        if not path.exists():
            return cls()
        entries = json.loads(path.read_text(encoding="utf-8"), parse_float=Decimal)
        keys = ("input_price", "output_price", "cache_creation_price", "cache_read_price")
        return cls(tuple(Tariff(**{**item, **{key: Decimal(str(item[key])) if item.get(key) is not None else None
                                             for key in keys if key in item}}) for item in entries))


@dataclass(frozen=True)
class CostEstimate:
    amount: Decimal | None
    currency: str | None
    status: str
    tariff_snapshot: str | None = None


class CostCalculator:
    @staticmethod
    def calculate(usage: TokenUsage | None, tariff: Tariff | None) -> CostEstimate:
        if tariff is None:
            return CostEstimate(None, None, "Тариф не настроен")
        if usage is None or usage.input_tokens is None or usage.output_tokens is None:
            return CostEstimate(None, tariff.currency, "Недостаточно статистики токенов", tariff.snapshot())
        if any(value is not None and (type(value) is not int or value < 0 or value > 2**63 - 1) for value in (
            usage.input_tokens, usage.output_tokens, usage.reasoning_tokens, usage.total_tokens,
            usage.cache_creation_tokens, usage.cache_read_tokens,
        )):
            return CostEstimate(None, tariff.currency, "Некорректная статистика токенов", tariff.snapshot())
        if (usage.cache_creation_tokens or 0) > 0 and tariff.cache_creation_price is None:
            return CostEstimate(None, tariff.currency, "Не указан тариф создания кеша", tariff.snapshot())
        if (usage.cache_read_tokens or 0) > 0 and tariff.cache_read_price is None:
            return CostEstimate(None, tariff.currency, "Не указан тариф чтения кеша", tariff.snapshot())
        input_tokens = usage.input_tokens
        if tariff.provider == "openai":
            cached = (usage.cache_creation_tokens or 0) + (usage.cache_read_tokens or 0)
            if cached > input_tokens:
                return CostEstimate(None, tariff.currency, "Неполная семантика статистики кеша", tariff.snapshot())
            input_tokens -= cached
        elif tariff.provider != "anthropic" and (usage.cache_creation_tokens or usage.cache_read_tokens):
            return CostEstimate(None, tariff.currency, "Неизвестная семантика статистики кеша", tariff.snapshot())
        amount = (
            Decimal(input_tokens) * tariff.input_price +
            Decimal(usage.output_tokens) * tariff.output_price +
            Decimal(usage.cache_creation_tokens or 0) * (tariff.cache_creation_price or 0) +
            Decimal(usage.cache_read_tokens or 0) * (tariff.cache_read_price or 0)
        ) / Decimal(tariff.unit_tokens)
        return CostEstimate(amount, tariff.currency, "Расчётная стоимость", tariff.snapshot())
