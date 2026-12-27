"""Offline tests for Day 19: ModelRetry self-correction and resilient CLI-safe error handling."""

from decimal import Decimal
from typing import Any

import httpx2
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
from sqlalchemy.exc import OperationalError

from ai_support.agent import (
    AgentDeps,
    create_llm_http_client,
    create_support_agent,
    run_agent_turn,
)
from ai_support.agent import tools as agent_tools
from ai_support.config import Settings
from ai_support.services import (
    CompareProductsOutput,
    ComparisonAttributeRow,
    ProductDetails,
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


def _latest_parts(messages: list[ModelMessage]) -> list[Any]:
    if not messages:
        return []
    return list(getattr(messages[-1], "parts", ()))


async def test_model_retry_self_corrects_invalid_category_in_search_products(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_search(session: Any, params: Any, **_: Any) -> SearchProductsOutput:
        if params.category == "videocards":
            return SearchProductsOutput(
                items=[],
                total_found=0,
                message=(
                    "Категория 'videocards' не найдена. "
                    "Доступные категории: gpus (Видеокарты), laptops (Ноутбуки)."
                ),
            )
        return SearchProductsOutput(
            items=[
                ProductSearchItem(
                    sku="GPU-ASUS-4070S",
                    name="ASUS RTX 4070 Super",
                    category_slug="gpus",
                    category_name="Видеокарты",
                    brand="ASUS",
                    price=Decimal("65000.00"),
                    stock_qty=4,
                    in_stock=True,
                    warranty_months=36,
                )
            ],
            total_found=1,
        )

    monkeypatch.setattr(agent_tools, "search_products", fake_search)
    retry_hints: list[str] = []

    def self_correcting_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        parts = _latest_parts(messages)
        for part in parts:
            if isinstance(part, ToolReturnPart) and part.outcome == "retried":
                retry_hints.append(str(part.content))
                return ModelResponse(
                    parts=[ToolCallPart("search_products", {"query": "RTX", "category": "gpus"})]
                )
            if isinstance(part, ToolReturnPart):
                return ModelResponse(
                    parts=[TextPart(f"Найдена карта {part.content['items'][0]['sku']}")]
                )
        return ModelResponse(
            parts=[ToolCallPart("search_products", {"query": "RTX", "category": "videocards"})]
        )

    settings = Settings()
    deps = AgentDeps(session_factory=_dummy_session_factory, settings=settings)  # type: ignore[arg-type]
    agent = create_support_agent(settings, model=FunctionModel(self_correcting_model))
    turn = await run_agent_turn(agent, "Покажи видеокарты RTX", deps=deps)

    assert turn.error is None
    assert "GPU-ASUS-4070S" in turn.answer
    assert len(retry_hints) == 1
    assert "gpus" in retry_hints[0]
    assert [tr.summary for tr in turn.tool_traces] == ["retry", "returned=1, total_found=1"]


async def test_model_retry_self_corrects_compare_under_two_skus_and_inverted_prices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_compare(session: Any, params: Any) -> CompareProductsOutput:
        return CompareProductsOutput(
            products=[
                ProductDetails(
                    sku=sku,
                    name=f"Model {sku}",
                    category_slug="gpus",
                    category_name="Видеокарты",
                    brand="ASUS",
                    price=Decimal("50000.00"),
                    stock_qty=3,
                    in_stock=True,
                    warranty_months=36,
                    return_days=14,
                    attributes={"vram_gb": 12},
                    description="desc",
                )
                for sku in params.skus
            ],
            attribute_matrix=[
                ComparisonAttributeRow(
                    attribute="vram_gb",
                    values={sku: 12 for sku in params.skus},
                    is_different=False,
                )
            ],
        )

    async def fake_search(session: Any, params: Any, **_: Any) -> SearchProductsOutput:
        return SearchProductsOutput(items=[], total_found=0, message="Нет товаров")

    monkeypatch.setattr(agent_tools, "compare_products", fake_compare)
    monkeypatch.setattr(agent_tools, "search_products", fake_search)

    compare_hints: list[str] = []

    def compare_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        parts = _latest_parts(messages)
        for part in parts:
            if isinstance(part, ToolReturnPart) and part.outcome == "retried":
                compare_hints.append(str(part.content))
                return ModelResponse(
                    parts=[ToolCallPart("compare_products", {"skus": ["GPU-1", "GPU-2"]})]
                )
            if isinstance(part, ToolReturnPart):
                return ModelResponse(parts=[TextPart("Сравнение готово.")])
        return ModelResponse(parts=[ToolCallPart("compare_products", {"skus": ["GPU-1"]})])

    settings = Settings()
    deps = AgentDeps(session_factory=_dummy_session_factory, settings=settings)  # type: ignore[arg-type]
    agent = create_support_agent(settings, model=FunctionModel(compare_model))
    turn = await run_agent_turn(agent, "Сравни видеокарты", deps=deps)
    assert turn.error is None
    assert turn.answer == "Сравнение готово."
    assert len(compare_hints) == 1
    assert "2 до 4" in compare_hints[0]

    # Inverted price_min > price_max triggers ModelRetry and recovers.
    price_hints: list[str] = []

    def price_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        parts = _latest_parts(messages)
        for part in parts:
            if isinstance(part, ToolReturnPart) and part.outcome == "retried":
                price_hints.append(str(part.content))
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            "search_products",
                            {"price_min": "50000", "price_max": "90000"},
                        )
                    ]
                )
            if isinstance(part, ToolReturnPart):
                return ModelResponse(parts=[TextPart("Поиск выполнен.")])
        return ModelResponse(
            parts=[ToolCallPart("search_products", {"price_min": "90000", "price_max": "50000"})]
        )

    agent2 = create_support_agent(settings, model=FunctionModel(price_model))
    turn2 = await run_agent_turn(agent2, "Найди товары от 50 до 90к", deps=deps)
    assert turn2.error is None
    assert turn2.answer == "Поиск выполнен."
    assert len(price_hints) == 1
    assert "price_min" in price_hints[0]


async def test_run_agent_turn_handles_db_timeout_and_db_error_gracefully(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prior_history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content="прошлый вопрос")]),
        ModelResponse(parts=[TextPart(content="прошлый ответ")]),
    ]

    async def timeout_search(session: Any, params: Any, **_: Any) -> SearchProductsOutput:
        raise TimeoutError("DB query timed out")

    monkeypatch.setattr(agent_tools, "search_products", timeout_search)

    def caller(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart("search_products", {"query": "RTX"})])

    settings = Settings()
    deps = AgentDeps(session_factory=_dummy_session_factory, settings=settings)  # type: ignore[arg-type]
    agent = create_support_agent(settings, model=FunctionModel(caller))

    timeout_turn = await run_agent_turn(
        agent,
        "Найди RTX",
        deps=deps,
        message_history=prior_history,
    )
    assert timeout_turn.error is not None
    assert timeout_turn.error.startswith("db_timeout")
    assert "таймаут" in timeout_turn.answer.lower()
    assert timeout_turn.message_history == prior_history

    async def broken_db_search(session: Any, params: Any, **_: Any) -> SearchProductsOutput:
        raise OperationalError("SELECT 1", {}, Exception("connection dropped"))

    monkeypatch.setattr(agent_tools, "search_products", broken_db_search)
    db_err_turn = await run_agent_turn(
        agent,
        "Найди RTX",
        deps=deps,
        message_history=prior_history,
    )
    assert db_err_turn.error is not None
    assert db_err_turn.error.startswith("db_error")
    assert "базы каталога" in db_err_turn.answer.lower()
    assert "SELECT 1" not in db_err_turn.answer
    assert db_err_turn.message_history == prior_history


async def test_run_agent_turn_handles_api_503_exhaustion_and_usage_limit_gracefully(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def no_sleep(_: float) -> None:
        return None

    def always_503(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(503, json={"error": {"message": "overloaded"}})

    settings = Settings().model_copy(
        update={
            "llm_api_key": "fake-key",
            "llm_max_retries": 2,
            "llm_retry_delay_seconds": 0.0,
            "agent_max_tool_calls": 3,
        }
    )
    http_client, retry_transport = create_llm_http_client(
        settings,
        transport=httpx2.MockTransport(always_503),
        sleep_fn=no_sleep,
    )
    try:
        agent_api = create_support_agent(settings, http_client=http_client)
        api_turn = await run_agent_turn(
            agent_api,
            "Привет",
            deps=AgentDeps(settings=settings),
            retry_transport=retry_transport,
        )
    finally:
        await http_client.aclose()

    assert api_turn.error is not None
    assert api_turn.error.startswith("llm_api_error")
    assert api_turn.metrics.http_retries == 2
    assert "перегружен" in api_turn.answer.lower()

    # UsageLimitExceeded caught cleanly without traceback.
    async def fast_search(session: Any, params: Any, **_: Any) -> SearchProductsOutput:
        return SearchProductsOutput(items=[], total_found=0)

    monkeypatch.setattr(agent_tools, "search_products", fast_search)

    def infinite_loop(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart("search_products", {"query": "RTX"})])

    deps = AgentDeps(session_factory=_dummy_session_factory, settings=settings)  # type: ignore[arg-type]
    agent_loop = create_support_agent(settings, model=FunctionModel(infinite_loop))
    limit_turn = await run_agent_turn(agent_loop, "Зацикли", deps=deps)

    assert limit_turn.error is not None
    assert limit_turn.error.startswith("usage_limit_exceeded")
    assert "лимит" in limit_turn.answer.lower()
    assert len(limit_turn.tool_traces) == 3

    # Persistent invalid arguments exhausting ModelRetry cap -> UnexpectedModelBehavior handled.
    def stubborn_bad_compare(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart("compare_products", {"skus": ["ONLY-ONE"]})])

    agent_bad = create_support_agent(settings, model=FunctionModel(stubborn_bad_compare), retries=1)
    bad_turn = await run_agent_turn(agent_bad, "Сравни один товар", deps=deps)
    assert bad_turn.error is not None
    assert bad_turn.error.startswith("model_retry_exhausted")
    assert "переформулировать" in bad_turn.answer.lower()
