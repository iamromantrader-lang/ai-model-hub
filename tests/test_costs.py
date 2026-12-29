from decimal import Decimal
from pathlib import Path

import pytest

from ai_model_hub.core.models import TokenUsage
from ai_model_hub.services.costs import CostCalculator, Tariff, TariffCatalog


def test_example_tariffs_match_verified_calculations():
    catalog = TariffCatalog.from_file(Path(__file__).resolve().parents[1] / "tariffs.example.json")
    cases = (
        ("anthropic", "anthropic/claude-sonnet-4-6", TokenUsage(92, 17, cache_creation_tokens=0,
                                                               cache_read_tokens=0), Decimal("0.136930")),
        ("openai", "openai/gpt-4.1-mini", TokenUsage(72, 5, cache_read_tokens=0),
         Decimal("0.009553")),
    )
    for provider, model, usage, expected in cases:
        estimate = CostCalculator.calculate(usage, catalog.get(provider, model))
        assert estimate.amount == expected
        assert estimate.currency == "RUB"


@pytest.mark.parametrize("cache_creation, cache_read", [(0, None), (None, 0), (0, 0)])
def test_zero_cache_tokens_do_not_require_cache_tariff(cache_creation, cache_read):
    tariff = Tariff("openai", "test-model", "USD", Decimal("2"), Decimal("4"), 1000, "2026-01-01")
    usage = TokenUsage(100, 50, cache_creation_tokens=cache_creation, cache_read_tokens=cache_read)
    result = CostCalculator.calculate(usage, tariff)
    assert result.amount == Decimal("0.4")
    assert result.status == "Расчётная стоимость"


@pytest.mark.parametrize("cache_creation, cache_read, status", [
    (1, None, "Не указан тариф создания кеша"),
    (None, 1, "Не указан тариф чтения кеша"),
])
def test_positive_cache_tokens_require_cache_tariff(cache_creation, cache_read, status):
    tariff = Tariff("openai", "test-model", "USD", Decimal("2"), Decimal("4"), 1000, "2026-01-01")
    usage = TokenUsage(100, 50, cache_creation_tokens=cache_creation, cache_read_tokens=cache_read)
    result = CostCalculator.calculate(usage, tariff)
    assert result.amount is None
    assert result.status == status


def test_catalog_preserves_small_decimal_price(tmp_path):
    path = tmp_path / "tariffs.json"
    path.write_text('[{"provider":"openai","model_id":"test-model","currency":"USD",'
                    '"input_price":1e-500,"output_price":2,"unit_tokens":1,"valid_date":"2026-01-01"}]',
                    encoding="utf-8")
    tariff = TariffCatalog.from_file(path).get("openai", "test-model")
    assert tariff.input_price == Decimal("1e-500")


@pytest.mark.parametrize("unit_tokens", [True, 1.5, Decimal("Infinity"), 0])
def test_invalid_tariff_unit_tokens(unit_tokens):
    with pytest.raises(ValueError, match="Некорректный тариф"):
        Tariff("openai", "test-model", "USD", Decimal("1"), Decimal("1"),
               unit_tokens, "2026-01-01")


@pytest.mark.parametrize("price", [float("nan"), "1", Decimal("NaN"), Decimal("Infinity")])
def test_invalid_tariff_price(price):
    with pytest.raises(ValueError, match="Некорректный тариф"):
        Tariff("openai", "test-model", "USD", price, Decimal("1"), 1, "2026-01-01")


@pytest.mark.parametrize("bad", [True, 1.5, Decimal("NaN"), -1, "5"])
def test_invalid_token_usage_has_unknown_cost(bad):
    tariff = Tariff("openai", "test-model", "USD", Decimal("1"), Decimal("1"), 1, "2026-01-01")
    usage = TokenUsage(10, 5, cache_read_tokens=bad)
    result = CostCalculator.calculate(usage, tariff)
    assert result.amount is None
    assert result.status == "Некорректная статистика токенов"
