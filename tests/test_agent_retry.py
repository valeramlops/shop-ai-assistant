"""Offline tests for Day 15: Pydantic AI agent core, HTTP 503/429 retry transport, and metrics."""

from decimal import Decimal

import httpx2
import pytest
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.usage import RunUsage

from ai_support.agent import (
    AgentDeps,
    RetryAsyncTransport,
    compute_run_metrics,
    create_llm_http_client,
    create_support_agent,
    estimate_cost_usd,
    run_agent_with_metrics,
)
from ai_support.config import Settings


def _chat_completion_json(content: str, *, prompt_tokens: int, completion_tokens: int) -> dict:
    return {
        "id": "chatcmpl-day15-1",
        "object": "chat.completion",
        "created": 1735300000,
        "model": "google/gemma-4-26b-a4b-it",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": content},
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


async def test_agent_retries_http_503_and_429_and_tracks_tokens_and_cost() -> None:
    statuses = [503, 429, 200]
    delays: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        delays.append(seconds)

    def mock_handler(request: httpx2.Request) -> httpx2.Response:
        status = statuses.pop(0)
        if status == 503:
            return httpx2.Response(503, json={"error": {"message": "service unavailable"}})
        if status == 429:
            return httpx2.Response(
                429,
                headers={"Retry-After": "1.2"},
                json={"error": {"message": "rate limited"}},
            )
        return httpx2.Response(
            200,
            json=_chat_completion_json(
                "Здравствуйте! Чем могу помочь?",
                prompt_tokens=1000,
                completion_tokens=200,
            ),
        )

    settings = Settings().model_copy(
        update={
            "llm_model": "google/gemma-4-26b-a4b-it",
            "llm_api_key": "fake-key",
            "llm_max_retries": 4,
            "llm_retry_delay_seconds": 2.5,
        }
    )
    http_client, retry_transport = create_llm_http_client(
        settings,
        transport=httpx2.MockTransport(mock_handler),
        sleep_fn=fake_sleep,
    )
    try:
        agent = create_support_agent(settings, http_client=http_client)
        answer, metrics = await run_agent_with_metrics(
            agent,
            "Привет",
            deps=AgentDeps(settings=settings),
            retry_transport=retry_transport,
        )
    finally:
        await http_client.aclose()

    assert answer == "Здравствуйте! Чем могу помочь?"
    assert delays == [2.5, 1.2]
    assert retry_transport.retry_statuses == [503, 429]
    assert metrics.http_retries == 2
    assert metrics.requests == 1
    assert metrics.input_tokens == 1000
    assert metrics.output_tokens == 200
    assert metrics.total_tokens == 1200
    assert metrics.elapsed_ms >= 0.0
    # google/gemma-4-26b-a4b-it pricing: (1000 * 0.15 + 200 * 0.45) / 1_000_000 = 0.000240 USD
    assert metrics.estimated_cost_usd == Decimal("0.000240")


async def test_agent_stops_after_max_retries_on_persistent_503() -> None:
    calls = 0

    async def no_sleep(_: float) -> None:
        return None

    def always_503(request: httpx2.Request) -> httpx2.Response:
        nonlocal calls
        calls += 1
        return httpx2.Response(503, json={"error": {"message": "down"}})

    settings = Settings().model_copy(
        update={"llm_api_key": "fake-key", "llm_max_retries": 2, "llm_retry_delay_seconds": 0.0}
    )
    http_client, retry_transport = create_llm_http_client(
        settings,
        transport=httpx2.MockTransport(always_503),
        sleep_fn=no_sleep,
    )
    try:
        agent = create_support_agent(settings, http_client=http_client)
        with pytest.raises(ModelHTTPError) as exc_info:
            await run_agent_with_metrics(
                agent,
                "Привет",
                deps=AgentDeps(settings=settings),
                retry_transport=retry_transport,
            )
    finally:
        await http_client.aclose()

    assert exc_info.value.status_code == 503
    assert calls == 3  # 1 initial + 2 retries
    assert retry_transport.retry_count == 2


async def test_retry_transport_does_not_retry_client_400_and_validates_args() -> None:
    calls = 0

    def always_400(request: httpx2.Request) -> httpx2.Response:
        nonlocal calls
        calls += 1
        return httpx2.Response(400, json={"error": {"message": "bad request"}})

    transport = RetryAsyncTransport(
        httpx2.MockTransport(always_400),
        max_retries=3,
        retry_delay_seconds=0.0,
    )
    async with httpx2.AsyncClient(transport=transport) as client:
        resp = await client.post("https://example.test/v1/chat/completions")

    assert resp.status_code == 400
    assert calls == 1
    assert transport.retry_count == 0

    with pytest.raises(ValueError, match="max_retries"):
        RetryAsyncTransport(httpx2.MockTransport(always_400), max_retries=-1)
    with pytest.raises(ValueError, match="retry_delay_seconds"):
        RetryAsyncTransport(httpx2.MockTransport(always_400), retry_delay_seconds=-0.5)


def test_compute_run_metrics_and_cost_estimation() -> None:
    usage = RunUsage(requests=2, tool_calls=3, input_tokens=2500, output_tokens=500)
    free_metrics = compute_run_metrics(
        usage,
        elapsed_ms=412.34,
        model_name="gemma-4-26b-a4b-it",
        http_retries=1,
    )
    assert free_metrics.requests == 2
    assert free_metrics.tool_calls == 3
    assert free_metrics.total_tokens == 3000
    assert free_metrics.elapsed_ms == 412.3
    assert free_metrics.estimated_cost_usd == Decimal("0.000000")
    assert free_metrics.http_retries == 1

    paid_cost = estimate_cost_usd(
        "google/gemma-4-31b-it",
        input_tokens=1_000_000,
        output_tokens=1_000_000,
    )
    assert paid_cost == Decimal("1.200000")

    with pytest.raises(ValueError, match="Token counts"):
        estimate_cost_usd("gemma-4-26b-a4b-it", input_tokens=-1, output_tokens=0)
