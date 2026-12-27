"""Deterministic Decimal-only checkout calculator (no floats, no DB writes, agent_ro only)."""

import re
from collections.abc import Sequence
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from typing import cast

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from ai_support.db.models import DeliveryRate, Product, PromoCode, StoreSetting
from ai_support.services.schemas import (
    CalculateCheckoutInput,
    CalculateCheckoutOutput,
    CheckoutLineItem,
    DeliveryMethod,
    DeliveryOptionQuote,
    PromoEvaluation,
)

_ZERO = Decimal("0.00")
_TWO_PLACES = Decimal("0.01")
_HUNDRED = Decimal("100")
_WHITESPACE_RE = re.compile(r"[\s\-]+")

CITY_TO_ZONE: dict[str, str] = {
    # Moscow & Moscow Oblast
    "moscow": "moscow",
    "москва": "moscow",
    "мск": "moscow",
    "мо": "moscow",
    "московская область": "moscow",
    "подмосковье": "moscow",
    "химки": "moscow",
    "мытищи": "moscow",
    "балашиха": "moscow",
    "подольск": "moscow",
    "королев": "moscow",
    "одинцово": "moscow",
    "люберцы": "moscow",
    # Saint Petersburg & Leningrad Oblast
    "spb": "spb",
    "спб": "spb",
    "питер": "spb",
    "санкт петербург": "spb",
    "ленинградская область": "spb",
    "ленобласть": "spb",
    "ло": "spb",
    # European Russia & Ural (regions_west)
    "regions_west": "regions_west",
    "regions west": "regions_west",
    "европейская часть": "regions_west",
    "урал": "regions_west",
    "казань": "regions_west",
    "екатеринбург": "regions_west",
    "нижний новгород": "regions_west",
    "самара": "regions_west",
    "краснодар": "regions_west",
    "ростов на дону": "regions_west",
    "ростов": "regions_west",
    "пермь": "regions_west",
    "уфа": "regions_west",
    "воронеж": "regions_west",
    "волгоград": "regions_west",
    "челябинск": "regions_west",
    "саратов": "regions_west",
    "тюмень": "regions_west",
    "тольятти": "regions_west",
    "ижевск": "regions_west",
    "ярославль": "regions_west",
    "калининград": "regions_west",
    "сочи": "regions_west",
    "тула": "regions_west",
    "рязань": "regions_west",
    "курск": "regions_west",
    "липецк": "regions_west",
    "белгород": "regions_west",
    "пенза": "regions_west",
    "киров": "regions_west",
    "чебоксары": "regions_west",
    "оренбург": "regions_west",
    # Siberia & Far East (regions_east)
    "regions_east": "regions_east",
    "regions east": "regions_east",
    "сибирь": "regions_east",
    "дальний восток": "regions_east",
    "дфо": "regions_east",
    "новосибирск": "regions_east",
    "красноярск": "regions_east",
    "омск": "regions_east",
    "иркутск": "regions_east",
    "хабаровск": "regions_east",
    "владивосток": "regions_east",
    "барнаул": "regions_east",
    "томск": "regions_east",
    "кемерово": "regions_east",
    "новокузнецк": "regions_east",
    "улан удэ": "regions_east",
    "чита": "regions_east",
    "якутск": "regions_east",
    "благовещенск": "regions_east",
    "южно сахалинск": "regions_east",
    "петропавловск камчатский": "regions_east",
    "магадан": "regions_east",
}


def quantize_money(amount: Decimal) -> Decimal:
    """Round any Decimal monetary amount to 2 decimal places using ROUND_HALF_UP."""
    return amount.quantize(_TWO_PLACES, rounding=ROUND_HALF_UP)


def resolve_delivery_zone(city_or_zone: str) -> str | None:
    """Resolve a Russian/English city name or zone code to a canonical delivery_rates.zone."""
    raw = city_or_zone.strip().lower().replace("ё", "е")
    if raw in CITY_TO_ZONE:
        return CITY_TO_ZONE[raw]
    normalized = _WHITESPACE_RE.sub(" ", raw).strip()
    if normalized in CITY_TO_ZONE:
        return CITY_TO_ZONE[normalized]
    # Also handle prefix forms like "г. Москва" or "город Казань".
    for prefix in ("г. ", "г ", "город "):
        if normalized.startswith(prefix):
            trimmed = normalized[len(prefix) :].strip()
            if trimmed in CITY_TO_ZONE:
                return CITY_TO_ZONE[trimmed]
    return None


def evaluate_promo_code(
    promo: PromoCode | None,
    *,
    requested_code: str,
    eligible_subtotal: Decimal,
    today: date,
    currency: str = "RUB",
) -> PromoEvaluation:
    """Validate promo code rules and calculate exact Decimal discount."""
    normalized_code = requested_code.strip().upper()
    if promo is None:
        return PromoEvaluation(
            code=normalized_code,
            applied=False,
            discount_amount=_ZERO,
            reason=f"Промокод {normalized_code!r} не найден.",
        )

    if not promo.is_active:
        return PromoEvaluation(
            code=promo.code,
            applied=False,
            discount_amount=_ZERO,
            reason=f"Промокод {promo.code!r} неактивен (акция закрыта).",
        )

    if promo.valid_until < today:
        return PromoEvaluation(
            code=promo.code,
            applied=False,
            discount_amount=_ZERO,
            reason=(
                f"Срок действия промокода {promo.code!r} истёк "
                f"{promo.valid_until.isoformat()}."
            ),
        )

    if eligible_subtotal < promo.min_order_amount:
        missing = quantize_money(promo.min_order_amount - eligible_subtotal)
        return PromoEvaluation(
            code=promo.code,
            applied=False,
            discount_amount=_ZERO,
            reason=(
                f"Минимальная сумма для промокода {promo.code!r} — "
                f"{quantize_money(promo.min_order_amount)} {currency} "
                f"(не хватает {missing} {currency})."
            ),
        )

    if promo.discount_type == "percent":
        discount = quantize_money((eligible_subtotal * promo.discount_value) / _HUNDRED)
    elif promo.discount_type == "fixed":
        discount = quantize_money(min(promo.discount_value, eligible_subtotal))
    else:
        raise ValueError(f"Unsupported promo discount_type: {promo.discount_type!r}")

    discount = min(discount, quantize_money(eligible_subtotal))
    label = (
        f"{quantize_money(promo.discount_value)}%"
        if promo.discount_type == "percent"
        else f"{quantize_money(promo.discount_value)} {currency}"
    )
    return PromoEvaluation(
        code=promo.code,
        applied=True,
        discount_amount=discount,
        reason=f"Применён промокод {promo.code!r} ({label}): скидка {discount} {currency}.",
    )


def evaluate_delivery_quotes(
    rates: Sequence[DeliveryRate],
    *,
    order_subtotal_after_promo: Decimal,
) -> list[DeliveryOptionQuote]:
    """Compute exact Decimal delivery costs and free-shipping threshold gaps for a zone."""
    quotes: list[DeliveryOptionQuote] = []
    for rate in rates:
        base_cost = quantize_money(rate.cost)
        free_from = (
            quantize_money(rate.free_from_amount) if rate.free_from_amount is not None else None
        )
        if base_cost == _ZERO:
            effective_cost = _ZERO
            is_free = True
            amount_to_free: Decimal | None = None
        elif free_from is not None and order_subtotal_after_promo >= free_from:
            effective_cost = _ZERO
            is_free = True
            amount_to_free = _ZERO
        elif free_from is not None:
            effective_cost = base_cost
            is_free = False
            amount_to_free = quantize_money(free_from - order_subtotal_after_promo)
        else:
            effective_cost = base_cost
            is_free = False
            amount_to_free = None

        quotes.append(
            DeliveryOptionQuote(
                zone=rate.zone,
                method=cast(DeliveryMethod, rate.method),
                cost=effective_cost,
                is_free=is_free,
                free_from_amount=free_from,
                amount_to_free_delivery=amount_to_free,
                days_min=rate.days_min,
                days_max=rate.days_max,
            )
        )

    quotes.sort(key=lambda quote: (quote.cost, quote.days_min, quote.method))
    return quotes


async def _load_checkout_settings(session: AsyncSession) -> tuple[str, bool]:
    stmt = select(StoreSetting.key, StoreSetting.value).where(
        StoreSetting.key.in_(("currency", "promo_applies_to_discounted_items"))
    )
    rows = {str(key): str(val) for key, val in (await session.execute(stmt)).all()}
    currency = rows.get("currency", "RUB").strip() or "RUB"
    promo_on_discounted = rows.get("promo_applies_to_discounted_items", "true").strip().lower() in {
        "1",
        "true",
        "yes",
    }
    return currency, promo_on_discounted


async def calculate_checkout(
    session: AsyncSession,
    params: CalculateCheckoutInput,
    *,
    today: date | None = None,
) -> CalculateCheckoutOutput:
    """Calculate cart subtotal, discounts, promo code, delivery, and total strictly in Decimal."""
    effective_today = today or date.today()
    currency, promo_on_discounted = await _load_checkout_settings(session)

    requested_skus_lower = [item.sku.lower() for item in params.items]
    product_rows = (
        await session.scalars(
            select(Product).where(func.lower(Product.sku).in_(requested_skus_lower))
        )
    ).all()
    products_by_lower = {product.sku.lower(): product for product in product_rows}

    line_items: list[CheckoutLineItem] = []
    missing_skus: list[str] = []
    out_of_stock_skus: list[str] = []
    stock_errors: list[str] = []

    items_subtotal = _ZERO
    catalog_discount_total = _ZERO
    promo_eligible_subtotal = _ZERO

    for req_item in params.items:
        product = products_by_lower.get(req_item.sku.lower())
        if product is None:
            missing_skus.append(req_item.sku)
            continue

        qty = Decimal(req_item.quantity)
        unit_price = quantize_money(product.price)
        unit_old_price = (
            quantize_money(product.old_price) if product.old_price is not None else None
        )
        line_subtotal = quantize_money(unit_price * qty)
        if unit_old_price is not None and unit_old_price > unit_price:
            line_catalog_discount = quantize_money((unit_old_price - unit_price) * qty)
        else:
            line_catalog_discount = _ZERO

        enough_stock = product.stock_qty >= req_item.quantity
        if not enough_stock:
            out_of_stock_skus.append(product.sku)
            stock_errors.append(
                f"{product.sku} (запрошено {req_item.quantity}, в наличии {product.stock_qty})"
            )

        line_items.append(
            CheckoutLineItem(
                sku=product.sku,
                name=product.name,
                quantity=req_item.quantity,
                unit_price=unit_price,
                unit_old_price=unit_old_price,
                line_subtotal=line_subtotal,
                catalog_discount=line_catalog_discount,
                stock_qty=product.stock_qty,
                in_stock=enough_stock,
            )
        )
        items_subtotal = quantize_money(items_subtotal + line_subtotal)
        catalog_discount_total = quantize_money(catalog_discount_total + line_catalog_discount)
        if promo_on_discounted or unit_old_price is None:
            promo_eligible_subtotal = quantize_money(promo_eligible_subtotal + line_subtotal)

    if missing_skus:
        return CalculateCheckoutOutput(
            ok=False,
            currency=currency,
            items=line_items,
            missing_skus=missing_skus,
            out_of_stock_skus=out_of_stock_skus,
            items_subtotal=items_subtotal,
            catalog_discount_total=catalog_discount_total,
            error=f"Товары с артикулами {', '.join(missing_skus)} не найдены в каталоге.",
        )

    if out_of_stock_skus:
        return CalculateCheckoutOutput(
            ok=False,
            currency=currency,
            items=line_items,
            out_of_stock_skus=out_of_stock_skus,
            items_subtotal=items_subtotal,
            catalog_discount_total=catalog_discount_total,
            error=f"Недостаточно товара на складе: {', '.join(stock_errors)}.",
        )

    warnings: list[str] = []
    promo_eval: PromoEvaluation | None = None
    promo_discount = _ZERO
    if params.promo_code is not None:
        promo_row = await session.scalar(
            select(PromoCode).where(func.upper(PromoCode.code) == params.promo_code.upper())
        )
        promo_eval = evaluate_promo_code(
            promo_row,
            requested_code=params.promo_code,
            eligible_subtotal=promo_eligible_subtotal,
            today=effective_today,
            currency=currency,
        )
        if promo_eval.applied:
            promo_discount = promo_eval.discount_amount
        else:
            warnings.append(promo_eval.reason)

    subtotal_after_promo = quantize_money(items_subtotal - promo_discount)

    zone = resolve_delivery_zone(params.city_or_zone)
    if zone is None:
        return CalculateCheckoutOutput(
            ok=False,
            currency=currency,
            items=line_items,
            items_subtotal=items_subtotal,
            catalog_discount_total=catalog_discount_total,
            promo=promo_eval,
            promo_discount=promo_discount,
            warnings=warnings,
            error=(
                f"Не удалось определить зону доставки для {params.city_or_zone!r}. "
                "Укажите крупный город РФ или зону: moscow, spb, regions_west, regions_east."
            ),
        )

    rates = (
        await session.scalars(select(DeliveryRate).where(DeliveryRate.zone == zone))
    ).all()
    if not rates:
        return CalculateCheckoutOutput(
            ok=False,
            currency=currency,
            items=line_items,
            items_subtotal=items_subtotal,
            catalog_discount_total=catalog_discount_total,
            promo=promo_eval,
            promo_discount=promo_discount,
            warnings=warnings,
            error=f"Для зоны доставки {zone!r} не настроены тарифы в БД.",
        )

    quotes = evaluate_delivery_quotes(
        rates,
        order_subtotal_after_promo=subtotal_after_promo,
    )

    selected_quote: DeliveryOptionQuote | None = None
    if params.delivery_method is not None:
        for quote in quotes:
            if quote.method == params.delivery_method:
                selected_quote = quote
                break
        if selected_quote is None:
            methods = ", ".join(q.method for q in quotes)
            return CalculateCheckoutOutput(
                ok=False,
                currency=currency,
                items=line_items,
                items_subtotal=items_subtotal,
                catalog_discount_total=catalog_discount_total,
                promo=promo_eval,
                promo_discount=promo_discount,
                available_delivery_options=quotes,
                warnings=warnings,
                error=(
                    f"Способ доставки {params.delivery_method!r} недоступен для зоны {zone!r}. "
                    f"Доступные способы: {methods}."
                ),
            )
    else:
        selected_quote = quotes[0]

    delivery_cost = selected_quote.cost
    total = quantize_money(subtotal_after_promo + delivery_cost)

    return CalculateCheckoutOutput(
        ok=True,
        currency=currency,
        items=line_items,
        items_subtotal=items_subtotal,
        catalog_discount_total=catalog_discount_total,
        promo=promo_eval,
        promo_discount=promo_discount,
        delivery=selected_quote,
        available_delivery_options=quotes,
        delivery_cost=delivery_cost,
        total=total,
        warnings=warnings,
        error=None,
    )
