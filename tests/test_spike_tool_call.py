"""Offline tests for scripts/spike_tool_call.py (tool JSON schema, HTTP 503/429 retry, CLI)."""

import json
from decimal import Decimal

import httpx2
import pytest
from openai import BadRequestError
from pydantic import ValidationError

from ai_support.config import Settings
from scripts.spike_tool_call import (
    build_search_products_tool_spec,
    create_spike_client,
    main,
    run_spike_question,
)


def _tool_call_completion_payload(arguments: dict[str, object]) -> dict[str, object]:
    return {
        "id": "chatcmpl-spike-1",
        "object": "chat.completion",
        "created": 1735000000,
        "model": "gemma-4-26b-a4b-it",
        "choices": [
            {
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "search_products",
                                "arguments": json.dumps(arguments, ensure_ascii=False),
                            },
                        }
                    ],
                },
            }
        ],
        "usage": {"prompt_tokens": 120, "completion_tokens": 35, "total_tokens": 155},
    }


def test_build_search_products_tool_spec_exposes_flat_schema() -> None:
    spec = build_search_products_tool_spec()
    assert spec["type"] == "function"
    fn = spec["function"]
    assert fn["name"] == "search_products"
    props = fn["parameters"]["properties"]
    assert {"query", "category", "brand", "sku", "price_min", "price_max", "sort_by"} <= set(
        props.keys()
    )


async def test_spike_retries_on_503_and_429_and_parses_tool_call() -> None:
    statuses = [503, 429, 200]
    seen_delays: list[float] = []

    async def fake_sleep(delay: float) -> None:
        seen_delays.append(delay)

    def handler(request: httpx2.Request) -> httpx2.Response:
        code = statuses.pop(0)
        if code != 200:
            return httpx2.Response(code, json={"error": {"message": "overloaded"}})
        payload = _tool_call_completion_payload(
            {
                "query": "игровая видеокарта RTX",
                "category": "gpus",
                "price_max": "70000",
                "in_stock_only": True,
                "limit": 5,
            }
        )
        return httpx2.Response(200, json=payload)

    settings = Settings().model_copy(
        update={
            "llm_api_key": "test-key",
            "llm_max_retries": 3,
            "llm_retry_delay_seconds": 1.5,
        }
    )
    client, retry_transport = create_spike_client(
        settings,
        transport=httpx2.MockTransport(handler),
        sleep_fn=fake_sleep,
    )
    try:
        result = await run_spike_question(
            client,
            model=settings.llm_model,
            question="Подбери RTX до 70000",
        )
    finally:
        await client.close()

    assert retry_transport.retry_count == 2
    assert seen_delays == [1.5, 1.5]
    assert result.tool_name == "search_products"
    assert result.parsed_args is not None
    assert result.parsed_args.category == "gpus"
    assert result.parsed_args.price_max == Decimal("70000")
    assert result.prompt_tokens == 120
    assert result.completion_tokens == 35
    assert result.latency_ms >= 0.0


async def test_spike_does_not_retry_400_and_validates_bad_tool_args() -> None:
    calls = 0

    def bad_request_handler(request: httpx2.Request) -> httpx2.Response:
        nonlocal calls
        calls += 1
        return httpx2.Response(400, json={"error": {"message": "bad schema"}})

    settings = Settings().model_copy(
        update={"llm_api_key": "test-key", "llm_max_retries": 3, "llm_retry_delay_seconds": 0.0}
    )
    client, retry_transport = create_spike_client(
        settings,
        transport=httpx2.MockTransport(bad_request_handler),
    )
    try:
        with pytest.raises(BadRequestError):
            await run_spike_question(client, model=settings.llm_model, question="тест")
    finally:
        await client.close()

    assert calls == 1
    assert retry_transport.retry_count == 0

    # Invalid arguments (price_min > price_max) from LLM must fail Pydantic validation.
    def bad_args_handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200,
            json=_tool_call_completion_payload({"price_min": "90000", "price_max": "50000"}),
        )

    client2, _ = create_spike_client(settings, transport=httpx2.MockTransport(bad_args_handler))
    try:
        with pytest.raises(ValidationError):
            await run_spike_question(client2, model=settings.llm_model, question="тест")
    finally:
        await client2.close()


def test_spike_cli_returns_error_when_api_key_missing(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("LLM_API_KEY", "")
    monkeypatch.setenv("LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/")
    exit_code = main(["--question", "тест"])
    assert exit_code == 1
    assert "LLM_API_KEY" in capsys.readouterr().err
