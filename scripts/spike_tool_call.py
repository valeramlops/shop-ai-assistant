"""Early Day 13 spike: verify OpenAI-compatible tool-calling (search_products) and 503 retries."""

import argparse
import asyncio
import sys
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any

import httpx2
from openai import AsyncOpenAI

from ai_support.config import Settings
from ai_support.services.schemas import SearchProductsInput

RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 503})
DEFAULT_SPIKE_QUESTIONS: tuple[str, ...] = (
    "Подбери игровую видеокарту RTX до 70000 рублей в наличии",
    "Покажи самые дешёвые ноутбуки ASUS со скидкой",
    "Найди товар по артикулу GPU-MSI-4060",
)
SPIKE_SYSTEM_PROMPT = (
    "Ты консультант интернет-магазина электроники «ТехноВектор». "
    "Для любых вопросов о товарах, ценах и наличии обязательно вызывай инструмент search_products "
    "с подходящими параметрами (category: gpus/laptops/cpus/motherboards/ram/storage/psus/"
    "monitors/keyboards/mice/headphones/desktops)."
)


class SpikeRetryTransport(httpx2.AsyncBaseTransport):
    """Async httpx2 transport retrying HTTP 503/429 responses with fixed delay."""

    def __init__(
        self,
        wrapped: httpx2.AsyncBaseTransport,
        *,
        max_retries: int = 4,
        retry_delay_seconds: float = 2.5,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if max_retries < 0:
            raise ValueError("max_retries cannot be negative")
        if retry_delay_seconds < 0:
            raise ValueError("retry_delay_seconds cannot be negative")
        self._wrapped = wrapped
        self.max_retries = max_retries
        self.retry_delay_seconds = retry_delay_seconds
        self._sleep = sleep_fn
        self.retry_count = 0

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        attempt = 0
        while True:
            response = await self._wrapped.handle_async_request(request)
            if response.status_code not in RETRYABLE_STATUS_CODES or attempt >= self.max_retries:
                return response
            await response.aclose()
            attempt += 1
            self.retry_count += 1
            await self._sleep(self.retry_delay_seconds)

    async def aclose(self) -> None:
        await self._wrapped.aclose()


@dataclass(frozen=True)
class SpikeResult:
    """Captured outcome of a single tool-calling probe request."""

    question: str
    model: str
    latency_ms: float
    tool_name: str | None
    parsed_args: SearchProductsInput | None
    raw_text: str | None
    prompt_tokens: int
    completion_tokens: int


def build_search_products_tool_spec() -> dict[str, Any]:
    """Return an OpenAI Chat Completions function-tool spec derived from SearchProductsInput."""
    return {
        "type": "function",
        "function": {
            "name": "search_products",
            "description": (
                "Гибридный поиск товаров в каталоге интернет-магазина электроники "
                "с фильтрами по категории, бренду, цене, наличию, скидке и сортировке."
            ),
            "parameters": SearchProductsInput.model_json_schema(),
        },
    }


def create_spike_client(
    settings: Settings,
    *,
    transport: httpx2.AsyncBaseTransport | None = None,
    sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> tuple[AsyncOpenAI, SpikeRetryTransport]:
    """Build an AsyncOpenAI client wired to Settings and SpikeRetryTransport."""
    base_transport = transport or httpx2.AsyncHTTPTransport()
    retry_transport = SpikeRetryTransport(
        base_transport,
        max_retries=settings.llm_max_retries,
        retry_delay_seconds=settings.llm_retry_delay_seconds,
        sleep_fn=sleep_fn,
    )
    http_client = httpx2.AsyncClient(
        transport=retry_transport,
        timeout=httpx2.Timeout(settings.llm_timeout_seconds),
    )
    client = AsyncOpenAI(
        api_key=settings.llm_api_key or "ollama",
        base_url=settings.llm_base_url,
        http_client=http_client,
        max_retries=0,
    )
    return client, retry_transport


async def run_spike_question(
    client: AsyncOpenAI,
    *,
    model: str,
    question: str,
) -> SpikeResult:
    """Send one shopper question and validate any returned search_products tool call."""
    started = time.perf_counter()
    completion = await client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SPIKE_SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ],
        tools=[build_search_products_tool_spec()],  # type: ignore[list-item]
        tool_choice="auto",
        temperature=0.0,
    )
    latency_ms = round((time.perf_counter() - started) * 1000.0, 1)

    message = completion.choices[0].message
    tool_name: str | None = None
    parsed_args: SearchProductsInput | None = None

    if message.tool_calls:
        first_call = message.tool_calls[0]
        func_call = getattr(first_call, "function", None)
        if func_call is not None:
            tool_name = str(func_call.name)
            if tool_name == "search_products":
                parsed_args = SearchProductsInput.model_validate_json(func_call.arguments)

    usage = completion.usage
    prompt_tokens = int(usage.prompt_tokens) if usage and usage.prompt_tokens is not None else 0
    completion_tokens = (
        int(usage.completion_tokens) if usage and usage.completion_tokens is not None else 0
    )

    return SpikeResult(
        question=question,
        model=model,
        latency_ms=latency_ms,
        tool_name=tool_name,
        parsed_args=parsed_args,
        raw_text=message.content,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
    )


async def run_spike_suite(
    settings: Settings,
    *,
    questions: Sequence[str] = DEFAULT_SPIKE_QUESTIONS,
) -> tuple[list[SpikeResult], int]:
    """Run all spike questions against the configured OpenAI-compatible provider."""
    client, retry_transport = create_spike_client(settings)
    results: list[SpikeResult] = []
    try:
        for question in questions:
            results.append(
                await run_spike_question(client, model=settings.llm_model, question=question)
            )
    finally:
        await client.close()
    return results, retry_transport.retry_count


def _requires_api_key(base_url: str) -> bool:
    lowered = base_url.lower()
    return "localhost" not in lowered and "127.0.0.1" not in lowered


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Day 13 LLM tool-call spike for search_products (with HTTP 503/429 retry)."
    )
    parser.add_argument(
        "--question",
        action="append",
        dest="questions",
        help="Custom question to probe (can be passed multiple times).",
    )
    args = parser.parse_args(argv)

    settings = Settings()
    if _requires_api_key(settings.llm_base_url) and not settings.llm_api_key.strip():
        print(
            "ERROR: LLM_API_KEY is empty in .env. Set LLM_API_KEY (or point LLM_BASE_URL to "
            "local Ollama) before running scripts/spike_tool_call.py.",
            file=sys.stderr,
        )
        return 1

    questions = tuple(args.questions) if args.questions else DEFAULT_SPIKE_QUESTIONS
    results, retries = asyncio.run(run_spike_suite(settings, questions=questions))
    print(f"Model: {settings.llm_model} | Base URL: {settings.llm_base_url} | Retries: {retries}")
    for idx, res in enumerate(results, start=1):
        print(
            f"{idx}. Q: {res.question}\n"
            f"   tool={res.tool_name} | latency={res.latency_ms}ms "
            f"| tokens={res.prompt_tokens}+{res.completion_tokens}"
        )
        if res.parsed_args is not None:
            print(f"   parsed_args={res.parsed_args.model_dump(exclude_none=True)}")
        elif res.raw_text:
            print(f"   text={res.raw_text}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
