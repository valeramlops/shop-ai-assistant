"""Offline tests for Day 18: multi-turn message_history chains and ProcessHistory trimming."""

from decimal import Decimal
from typing import Any

import pytest
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from ai_support.agent import (
    AgentDeps,
    create_support_agent,
    run_agent_turn,
    trim_message_history,
)
from ai_support.agent import tools as agent_tools
from ai_support.config import Settings
from ai_support.services import (
    CalculateCheckoutOutput,
    DeliveryOptionQuote,
    ProductDetails,
    ProductDetailsOutput,
    ProductSearchItem,
    SearchProductsOutput,
)


class _DummySession:
    async def __aenter__(self) -> "_DummySession":
        return self

    async def __aexit__(self, *_: object) -> None:
        return None

    async def rollback(self) -> None:
        return None


def _dummy_session_factory() -> _DummySession:
    return _DummySession()


def _last_user_prompt(messages: list[ModelMessage]) -> str:
    for msg in reversed(messages):
        if isinstance(msg, ModelRequest):
            for part in msg.parts:
                if isinstance(part, UserPromptPart) and isinstance(part.content, str):
                    return part.content
    return ""


def _last_tool_return(messages: list[ModelMessage]) -> ToolReturnPart | None:
    if not messages:
        return None
    last = messages[-1]
    if isinstance(last, ModelRequest):
        for part in last.parts:
            if isinstance(part, ToolReturnPart):
                return part
    return None


def test_trim_message_history_preserves_tool_call_return_boundaries() -> None:
    # Build 3 complete turns where turn 2 includes a ToolCallPart -> ToolReturnPart pair.
    messages: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content="turn 1")]),
        ModelResponse(parts=[TextPart(content="reply 1")]),
        ModelRequest(parts=[UserPromptPart(content="turn 2")]),
        ModelResponse(parts=[ToolCallPart("search_products", {"query": "RTX"}, tool_call_id="c1")]),
        ModelRequest(
            parts=[ToolReturnPart("search_products", {"items": []}, tool_call_id="c1")]
        ),
        ModelResponse(parts=[TextPart(content="reply 2")]),
        ModelRequest(parts=[UserPromptPart(content="turn 3")]),
        ModelResponse(parts=[TextPart(content="reply 3")]),
    ]

    # Slicing blindly at [-4:] would start at ToolReturnPart (invalid for LLM APIs!).
    # trim_message_history must advance cleanly to turn 3's UserPromptPart.
    trimmed = trim_message_history(messages, max_messages=4)
    assert isinstance(trimmed[0], ModelRequest)
    assert any(isinstance(p, UserPromptPart) for p in trimmed[0].parts)
    assert not any(isinstance(p, ToolReturnPart) for p in trimmed[0].parts)
    assert len(trimmed) == 2

    # When max_messages covers turn 2 + turn 3 (6 messages), turn 2 stays completely intact.
    trimmed_six = trim_message_history(messages, max_messages=6)
    assert len(trimmed_six) == 6
    assert isinstance(trimmed_six[0], ModelRequest)
    assert trimmed_six[0].parts[0].content == "turn 2"  # type: ignore[union-attr]

    # Single active turn longer than max_messages keeps its opening UserPromptPart.
    long_active_turn: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content="turn 1")]),
        ModelResponse(parts=[ToolCallPart("search_products", {}, tool_call_id="a")]),
        ModelRequest(parts=[ToolReturnPart("search_products", {}, tool_call_id="a")]),
        ModelResponse(parts=[ToolCallPart("get_product_details", {}, tool_call_id="b")]),
        ModelRequest(parts=[ToolReturnPart("get_product_details", {}, tool_call_id="b")]),
    ]
    kept = trim_message_history(long_active_turn, max_messages=3)
    assert len(kept) == 5
    assert isinstance(kept[0], ModelRequest)
    assert any(isinstance(p, UserPromptPart) for p in kept[0].parts)

    with pytest.raises(ValueError, match="max_messages"):
        trim_message_history(messages, max_messages=0)


async def test_four_turn_dialog_chain_resolves_contextual_followups(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gpu_expensive = ProductSearchItem(
        sku="GPU-ASUS-4070S",
        name="Видеокарта ASUS RTX 4070 Super",
        category_slug="gpus",
        category_name="Видеокарты",
        brand="ASUS",
        price=Decimal("65000.00"),
        stock_qty=4,
        in_stock=True,
        warranty_months=36,
    )
    gpu_cheap = ProductSearchItem(
        sku="GPU-MSI-4060",
        name="Видеокарта MSI RTX 4060",
        category_slug="gpus",
        category_name="Видеокарты",
        brand="MSI",
        price=Decimal("35000.00"),
        stock_qty=10,
        in_stock=True,
        warranty_months=36,
    )

    async def fake_search(session: Any, params: Any, **_: Any) -> SearchProductsOutput:
        items = [gpu_cheap, gpu_expensive] if params.sort_by == "price_asc" else [
            gpu_expensive,
            gpu_cheap,
        ]
        return SearchProductsOutput(items=items, total_found=2)

    async def fake_details(session: Any, params: Any) -> ProductDetailsOutput:
        return ProductDetailsOutput(
            found=True,
            product=ProductDetails(
                sku=params.sku,
                name="Видеокарта ASUS RTX 4070 Super",
                category_slug="gpus",
                category_name="Видеокарты",
                brand="ASUS",
                price=Decimal("65000.00"),
                stock_qty=4,
                in_stock=True,
                warranty_months=36,
                return_days=14,
                attributes={"vram_gb": 12},
                description="Тихое охлаждение.",
            ),
        )

    async def fake_checkout(session: Any, params: Any, **_: Any) -> CalculateCheckoutOutput:
        return CalculateCheckoutOutput(
            ok=True,
            items_subtotal=Decimal("65000.00"),
            delivery=DeliveryOptionQuote(
                zone="moscow",
                method="courier",
                cost=Decimal("0.00"),
                is_free=True,
                free_from_amount=Decimal("15000.00"),
                amount_to_free_delivery=Decimal("0.00"),
                days_min=1,
                days_max=2,
            ),
            delivery_cost=Decimal("0.00"),
            total=Decimal("65000.00"),
        )

    monkeypatch.setattr(agent_tools, "search_products", fake_search)
    monkeypatch.setattr(agent_tools, "get_product_details", fake_details)
    monkeypatch.setattr(agent_tools, "calculate_checkout", fake_checkout)

    def context_aware_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        tool_ret = _last_tool_return(messages)
        prompt = _last_user_prompt(messages).lower()

        # Collect prior tool returns from message_history to emulate multi-turn context use.
        prior_returns: list[ToolReturnPart] = [
            part
            for msg in messages
            if isinstance(msg, ModelRequest)
            for part in msg.parts
            if isinstance(part, ToolReturnPart)
        ]

        if "подбери" in prompt:
            if tool_ret is None:
                return ModelResponse(
                    parts=[ToolCallPart("search_products", {"query": "RTX", "category": "gpus"})]
                )
            skus = [item["sku"] for item in tool_ret.content["items"]]
            return ModelResponse(parts=[TextPart(f"Найдены: {', '.join(skus)}")])

        if "дешевле" in prompt:
            if tool_ret is None:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            "search_products",
                            {"query": "RTX", "category": "gpus", "sort_by": "price_asc"},
                        )
                    ]
                )
            skus = [item["sku"] for item in tool_ret.content["items"]]
            return ModelResponse(parts=[TextPart(f"По возрастанию цены: {', '.join(skus)}")])

        if "у второго" in prompt:
            if tool_ret is None:
                last_search = next(
                    r for r in reversed(prior_returns) if r.tool_name == "search_products"
                )
                second_sku = last_search.content["items"][1]["sku"]
                return ModelResponse(
                    parts=[ToolCallPart("get_product_details", {"sku": second_sku})]
                )
            prod = tool_ret.content["product"]
            return ModelResponse(
                parts=[TextPart(f"У {prod['sku']} гарантия {prod['warranty_months']} мес.")]
            )

        if "посчитай его" in prompt:
            if tool_ret is None:
                last_details = next(
                    r for r in reversed(prior_returns) if r.tool_name == "get_product_details"
                )
                sku = last_details.content["product"]["sku"]
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            "calculate_checkout",
                            {
                                "items": [{"sku": sku, "quantity": 1}],
                                "city_or_zone": "Москва",
                                "delivery_method": "courier",
                            },
                        )
                    ]
                )
            return ModelResponse(parts=[TextPart(f"Итого: {tool_ret.content['total']} RUB")])

        return ModelResponse(parts=[TextPart("Уточните запрос.")])

    settings = Settings()
    deps = AgentDeps(session_factory=_dummy_session_factory, settings=settings)  # type: ignore[arg-type]
    agent = create_support_agent(settings, model=FunctionModel(context_aware_model))

    t1 = await run_agent_turn(agent, "Подбери видеокарты RTX", deps=deps)
    assert "GPU-ASUS-4070S" in t1.answer
    assert [tr.tool_name for tr in t1.tool_traces] == ["search_products"]

    t2 = await run_agent_turn(
        agent, "Покажи дешевле", deps=deps, message_history=t1.message_history
    )
    assert t2.answer == "По возрастанию цены: GPU-MSI-4060, GPU-ASUS-4070S"
    assert [tr.tool_name for tr in t2.tool_traces] == ["search_products"]

    t3 = await run_agent_turn(
        agent, "А у второго есть гарантия?", deps=deps, message_history=t2.message_history
    )
    assert t3.answer == "У GPU-ASUS-4070S гарантия 36 мес."
    assert [tr.tool_name for tr in t3.tool_traces] == ["get_product_details"]

    t4 = await run_agent_turn(
        agent, "Посчитай его с доставкой в Москву", deps=deps, message_history=t3.message_history
    )
    assert t4.answer == "Итого: 65000.00 RUB"
    assert [tr.tool_name for tr in t4.tool_traces] == ["calculate_checkout"]


async def test_process_history_capability_caps_messages_sent_to_model() -> None:
    seen_lengths: list[int] = []

    def counter_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen_lengths.append(len(messages))
        return ModelResponse(parts=[TextPart("ok")])

    settings = Settings()
    deps = AgentDeps(settings=settings)
    agent = create_support_agent(
        settings,
        model=FunctionModel(counter_model),
        register_tools=False,
        max_history_messages=4,
    )

    history: list[ModelMessage] = []
    for idx in range(5):
        turn = await run_agent_turn(agent, f"Реплика {idx}", deps=deps, message_history=history)
        history = turn.message_history

    # Because max_history_messages=4 trims older turns on user boundaries before every request,
    # the model never receives more than 4 messages.
    assert max(seen_lengths) <= 4
